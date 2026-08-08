# Graph Export

An offline exporter that writes the denoiser's tensor DAG as `.onnx` files — one set for the model
as it ships, one for the model the calibrator actually sees — so that both can be opened in Netron
side by side.

Status: implemented in `deepcompressor/graph/export.py`, with the annotations it hangs on the nodes
in `deepcompressor/graph/annotate.py`. Run it as:

```bash
python -m deepcompressor.graph.export examples/diffusion/configs/model/flux2-klein.yaml --device cuda
```

`tools/diffusion/model_outline.py` reads the same annotations to build the payload behind
`tools/graph_viewer/outline.html`, so the two views cannot disagree about what shares a scale.

## 1. The problem this replaces

An earlier draft of this document described a bespoke web viewer and took its topology from
`tests/golden/struct_key_modules.json`. Both were wrong.

The golden file is a *list of layers*, not a graph. Every entry is
`[quant_key, module_path, module_type, parent_struct, field]` — only the quantizable Linear and
Conv2d modules, with no edges, no tensors, and none of the norms, attentions, residual adds, cats or
splits that connect them. Anything drawn from it is missing the connective tissue by construction.

The real graph already exists. `GraphProbe` (`deepcompressor/graph/probe.py`) captures one forward
pass as a `GraphTrace` holding every tensor's shape, dtype, producer and consumers, plus every module
call and every torch operator. Today it is computed, hashed for a fingerprint, and thrown away; only
the derived `GraphTransformSpec` reaches disk.

The trace is also captured at only one point in time. `probe_module` runs against the unpatched model
(`apply_patches=False`, `probe.py:267`), and nothing probes the model again after the transforms are
applied. So the shape the calibrator quantizes has never been recorded at all.

## 2. Why before and after must both be drawn

The transforms are not cosmetic — they decide what a scale group can be. For `flux2-klein` the spec
applies 65 of them:

| Before | After | Consequence |
| ------ | ----- | ----------- |
| `to_q`, `to_k`, `to_v` as three Linears | one `to_qkv` (`fuse_qkv`, 10×) | the three are forced onto one scale |
| one fused `to_qkv_mlp_proj` Linear | `SplitOutputLinear`, 4 ways (`split_output`, 31×) | q/k/v and the FFN up-projection share one input, so one smoothing scale must serve both |
| `proj_out` Linear | `ConcatLinear` (`split_input`, 20×) | each input segment gets its own scale |
| Linear | `ShiftedLinear` (`shift_unsigned`, 4×) | the activation becomes unsigned |

A reader looking only at the *after* graph sees `attn.to_qkv_mlp_proj.linears.{0,1,2,3}` and has no
way to tell that this is a deepcompressor artifact rather than something Flux2 ships. A reader
looking only at the *before* graph cannot tell why those four projections are quantized as a unit.
The pair is the explanation; neither half is.

## 3. Output

Everything lands in `configs/graph/<model>.views/`. The whole denoiser is too large to read at once
— for `flux2-klein` the full graph is 25 blocks — so alongside the two whole-model files the
exporter writes one pair per repeated block:

- `full.before.onnx`, `full.after.onnx` — the whole denoiser.
- `<family>.<index>.before.onnx`, `<family>.<index>.after.onnx` — one block, which is the unit
  anyone actually reads. 26 pairs for `flux2-klein`, 2.4 MB in total.
- `index.json` — the manifest: every view, its node counts on both sides, and `stale_spec`.
- `diff.md` — the transforms by kind and their consequence, then which module paths disappeared and
  which appeared, folded so that one row stands for all 20 copies of a path rather than 20 rows.

Nothing is rendered by us. Netron opens the `.onnx` files; the diff is read as text.

The spec's fingerprint is checked against the probed graph, but a mismatch is a note on the output
(`stale_spec` in the manifest, a callout at the top of `diff.md`) rather than a refusal: this is a
picture, and `apply_graph_transforms` raises on its own if a path no longer resolves. Pass
`--strict` to restore the hard gate.

The `.onnx` files are graph descriptions, not runnable models. No weight data is written — a node
records its parameter shapes as attributes instead, which keeps the files at a few megabytes and
keeps Netron responsive. `onnx.checker.check_model` will reject them and must not be called.

## 4. Where the data comes from

The exporter is a standalone offline script that touches no calibration code:

1. `config.pipeline.build(device, apply_patches=False)` → the raw model.
2. `probe_module(model, *input_args, **input_kwargs)` → **before trace**, using the sample recorded
   in the spec's `probe.sample` field.
3. `GraphTransformSpec.load(...)` then `spec.validate_trace(before_trace)` → fingerprint check.
4. `apply_graph_transforms(model, spec)`, then `DiffusionModelStruct.construct(model)`, then
   `prune_graph_transform_sources(model, spec)`. The struct is built *between* the two, exactly as
   `ptq()` does it: the attention layout is resolved from `to_q`/`to_k`/`to_v`, which the prune then
   removes, so building it afterwards would leave the attention structs unresolved.
5. `probe_module(model, ...)` again → **after trace**.
6. `quantization_facts(struct, quant_config=config.quant)` → per-node quantization metadata for the
   after graph only, since the struct is built on the transformed model. It mirrors
   `DiffusionQuantConfig.organize` when resolving tiers, so the picture cannot claim a tier the run
   would not apply.

Running the probe twice costs two forward passes on one calibration sample. Doing it here rather
than inside `prepare_graph_transforms` keeps the calibration path unchanged, which matters more than
the saved forward pass.

The legacy path (models with no spec, patched by `replace_fused_linear_with_concat_linear` and
friends) fits the same shape: swap step 4 for the plugin's patch functions. Not needed for
`flux2-klein`.

## 5. Mapping a trace onto an ONNX graph

`GraphTrace` and `GraphProto` line up almost one to one.

| Trace | ONNX | Notes |
| ----- | ---- | ----- |
| `GraphTensor` | `ValueInfoProto` | `shape` and `dtype` map directly; torch dtype strings need a small lookup table, including `bfloat16` → `BFLOAT16` |
| `GraphModuleCall` | `NodeProto` | `name` = `path` (plus `call_index` when a module is called more than once), `op_type` from the module class |
| `GraphOperatorCall` | `NodeProto` | `op_type` = the torch function name |
| no producer | `graph.input` | so Netron shows them at the top |
| no consumer | `graph.output` | |

Two details decide whether the result is readable.

**Which modules become nodes.** The trace records *every* level — the root, each block, each
attention, each Linear. Emitting all of them would draw the same computation several times over. A
module call is a node only if it is a leaf: no other recorded call has a path that extends it. The
containing paths are still visible, because a leaf's node name is its full dotted path.

**Which operators survive.** Each `GraphOperatorCall` carries the `scope` it ran in. An operator
whose scope is a leaf module is already represented by that module's node and is dropped —
`F.linear` inside a `Linear` adds nothing. What remains are the operators running between modules:
residual adds, `cat`, `split`, `matmul`, `softmax`, `scaled_dot_product_attention`, activations.
Pure plumbing (`to`, `contiguous`, `clone`, `detach`) is dropped as well.

Dropping an operator breaks the chain: if `cat → contiguous → Linear` loses its middle, the Linear's
input tensor has no producer. Every dropped operator is single-in single-out, so its output is
unioned into its input's equivalence class and the edge closes back up. This is the one place the
implementation can quietly produce a disconnected graph, so it needs a test that asserts every
non-input tensor in the emitted graph has a producer.

Tensor ids are `tensor:0`, `tensor:1`, … which read poorly in Netron. Renaming each to
`<producer_node>/out:<k>` before emission costs nothing and makes the graph navigable.

For `op_type`, prefer the standard ONNX spelling where one exists (`Gemm`, `LayerNormalization`,
`Softmax`, `Concat`, `Split`) so Netron draws its familiar icons, and keep the full Python class name
in a `module_type` attribute. Everything with no standard equivalent — `SplitOutputLinear`,
`ConcatLinear`, `ShiftedLinear`, `FusedQKVLinear` — keeps its class name under a `deepcompressor`
domain.

## 6. Node attributes

Two families, from `deepcompressor/graph/annotate.py`.

**Provenance** (`transform_provenance`), from the spec alone, on both graphs. This is the half a
reader cannot recover from the picture: in the after graph `attn.to_qkv` is an ordinary Linear and
the three projections folded into it are gone, and in the before graph those three look independent.
Each side is told the other half.

| Attribute | Meaning |
| --------- | ------- |
| `transform` | the kind that touched this path — `fuse_qkv`, `split_output`, `split_input`, `shift_unsigned` |
| `transform_effect` | what it does to a scale, in one sentence |
| `fused_from` / `fused_into` | the sources a target absorbed / the target a source was folded into |
| `carved_from` / `replaced_by` | the Linear a sub-Linear was cut out of / the paths that replaced a Linear |
| `transform_skipped`, `transform_skip_reason` | from the spec's `skipped` list |

**Quantization** (`quantization_facts`), from the struct, on the after graph only.

| Attribute | Source |
| --------- | ------ |
| `quant_key` | `named_key_modules()` |
| `tier` | `expand_layer_overrides()` → `w4a4` / `w4a16` / `bf16` |
| `techniques` | the same decision: weights, inputs, outputs, smoothing, low-rank branch, GPTQ |
| `weight_group`, `weight_group_members` | `iter_projection_groups()` — quantized as one weight, sharing one low-rank branch |
| `input_group`, `input_group_members` | `unite_shared_inputs()` — reading one tensor, so sharing one input quantizer and one smoothing scale |
| `weight_shape`, `weight_dtype` | the module's own `weight` |
| `module_type` | the Python class, when `op_type` was normalized away |

The two group attributes are deliberately separate. An earlier draft of this document had a single
`scale_group`, which cannot describe `flux2-klein`'s single-stream block: `to_qkv_mlp_proj` splits
four ways, q/k/v are quantized as one weight while the feed-forward up-projection is quantized as
its own — a different quant key entirely — yet all four read one tensor and are therefore forced
onto one smoothing scale. One field would have had to claim either three or four and be wrong
either way.

## 7. What is tested

`tests/test_graph_export.py`. The one place the writer can quietly produce a wrong picture is the
alias union: dropping a no-op re-points the edge it sat on, and getting that wrong disconnects the
graph without any error. `test_every_edge_has_a_producer_or_is_a_graph_input` asserts the invariant
on both stages rather than leaving it to be eyeballed in Netron.

Only an operator with exactly one output may be folded into an edge. Folding away a `split` or a
`chunk` would union several different values into one, and every consumer would then appear to read
the whole tensor. This is not hypothetical: `SplitOutputLinear` concatenates its four parts and the
block splits them straight back apart, so q, k, v and the feed-forward branch would be drawn as a
flat parallel fan-out off the concatenation instead of as disjoint slices. `_is_passthrough` has the
guard, and `tests/test_model_outline_flow.py` holds the same line for the outline viewer's
`build_flow`, which did not.

## 8. Still open

- The distribution panel in the outline viewer is a placeholder; weight and activation histograms
  need the calibration artifacts wired in.
- `configs/graph/flux2-klein.graph.yaml` no longer matches the probed graph. Every transform still
  resolves, so both views draw, but the spec was derived from a different graph than the one the
  model produces today and should be regenerated with `prepare_graph_transforms(refresh=True)`.
- The legacy path — models with no spec, patched by `replace_fused_linear_with_concat_linear` and
  friends — gets no provenance, because there is no spec to read it from. `model_outline.py` already
  takes that path when no spec exists; the annotations would have to be derived from the patch
  functions instead.
