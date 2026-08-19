# Graph Export

The exporter draws the denoiser's tensor graph as `.onnx` files you open in Netron — one set for the
model as it ships, one for the model the calibrator actually quantizes — plus a text diff of what
changed between them.

Use it when you need to see the model the way quantization sees it: which projections were fused or
split before calibration, which modules therefore share a scale, and whether the graph spec you are
carrying still matches the model in front of you.

If your question is "did I write this plugin's quantization configuration correctly", the outline
viewer (`tools/diffusion/model_outline.py`) is the faster answer — it reads the same annotations, so
the two views cannot disagree about what shares a scale. Reach for the exporter when you need the
edges: what feeds what, and where a transform moved a boundary.

## Run it

The exporter and its viewer are the only things in the repository that need `onnx` and `netron`,
so they are an optional dependency group:

```bash
poetry install --with graph
```

```bash
python -m deepcompressor.graph.export examples/diffusion/configs/model/flux2-klein.yaml --device cuda
```

| Option | Meaning |
| ------ | ------- |
| `configs` | Diffusion model and quantization YAMLs, positional, layered the same way a PTQ run layers them |
| `--spec` | Graph spec YAML. Defaults to `configs/graph/<model>.graph.yaml` |
| `--sample` | Calibration `.pt` sample to trace with. Defaults to the one the spec names |
| `--output-dir` | Defaults to `configs/graph/<model>.views` |
| `--device` | Defaults to `cpu`; `cuda` is much faster and the graph is identical |
| `--strict` | Fail on a stale spec fingerprint instead of noting it in the output |

The run costs two forward passes on one calibration sample — one before the transforms, one after.

## What you get

Everything lands in `configs/graph/<model>.views/`. A whole denoiser is too large to read at once, so
alongside the full graph the exporter writes one pair per repeated block, which is the unit anyone
actually reads:

| File | Contents |
| ---- | -------- |
| `full.before.onnx`, `full.after.onnx` | The whole denoiser |
| `<family>.<index>.before.onnx`, `<family>.<index>.after.onnx` | One block. For `flux2-klein`: 26 pairs, 2.4 MB in total |
| `index.json` | Manifest — every view, node counts on both sides, and `stale_spec` |
| `diff.md` | The transforms by kind and what each does to a scale, then which module paths disappeared and which appeared, folded so one row stands for all 20 copies of a path |

Netron renders the `.onnx` files; `diff.md` is read as text. Nothing is rendered by this repository.

These `.onnx` files are graph *descriptions*, not runnable models: no weight data is written, and a
node records its parameter shapes as attributes instead. That is what keeps the files at a few
megabytes and Netron responsive. `onnx.checker.check_model` will reject them, by design — do not
call it.

## Reading the pair

The transforms are not cosmetic. They decide what a scale group can be, and that is the whole reason
both graphs are drawn. For `flux2-klein` the spec applies 65 of them:

| Before | After | Consequence |
| ------ | ----- | ----------- |
| `to_q`, `to_k`, `to_v` as three Linears | one `to_qkv` (`fuse_qkv`, 10×) | the three are forced onto one scale |
| one fused `to_qkv_mlp_proj` Linear | `SplitOutputLinear`, 4 ways (`split_output`, 31×) | q/k/v and the FFN up-projection share one input, so one smoothing scale must serve both |
| `proj_out` Linear | `ConcatLinear` (`split_input`, 20×) | each input segment gets its own scale |
| Linear | `ShiftedLinear` (`shift_unsigned`, 4×) | the activation becomes unsigned |

Read either graph alone and you get a wrong impression. In the *after* graph,
`attn.to_qkv_mlp_proj.linears.{0,1,2,3}` looks like something the model ships, when it is this
framework's doing. In the *before* graph, those four projections look independent, giving no hint
why they are quantized as a unit. The pair is the explanation; neither half is.

Each side carries provenance attributes telling you the other half — see the tables below.

## Node attributes

Two families, both produced by `deepcompressor/graph/annotate.py`.

**Provenance** (`transform_provenance`) comes from the spec alone and is attached to both graphs.

| Attribute | Meaning |
| --------- | ------- |
| `transform` | The kind that touched this path — `fuse_qkv`, `split_output`, `split_input`, `shift_unsigned` |
| `transform_effect` | What it does to a scale, in one sentence |
| `fused_from` / `fused_into` | The sources a target absorbed / the target a source was folded into |
| `carved_from` / `replaced_by` | The Linear a sub-Linear was cut out of / the paths that replaced a Linear |
| `transform_skipped`, `transform_skip_reason` | From the spec's `skipped` list |

**Quantization** (`quantization_facts`) comes from the struct and is attached to the after graph
only, because the struct is built on the transformed model.

| Attribute | Source |
| --------- | ------ |
| `quant_key` | `named_key_modules()` |
| `tier` | `expand_layer_overrides()` → `w4a4` / `w4a16` / `bf16` |
| `techniques` | The same decision: weights, inputs, outputs, smoothing, low-rank branch, GPTQ |
| `weight_group`, `weight_group_members` | `iter_projection_groups()` — quantized as one weight, sharing one low-rank branch |
| `input_group`, `input_group_members` | `unite_shared_inputs()` — reading one tensor, so sharing one input quantizer and one smoothing scale |
| `weight_shape`, `weight_dtype` | The module's own `weight` |
| `module_type` | The Python class, when `op_type` was normalized away |

The two group attributes are deliberately separate, and `flux2-klein`'s single-stream block is why.
There, `to_qkv_mlp_proj` splits four ways: q/k/v are quantized as one weight while the feed-forward
up-projection is quantized as its own — a different quant key entirely — yet all four read one
tensor and are therefore forced onto one smoothing scale. A single `scale_group` field would have to
claim either three members or four, and would be wrong either way.

`quantization_facts` mirrors `DiffusionQuantConfig.organize` when it resolves tiers, so the picture
cannot claim a tier the run would not apply.

## How it works

The exporter is a standalone offline script in `deepcompressor/graph/export.py`. It touches no
calibration code:

1. `config.pipeline.build(device, apply_patches=False)` — the raw model.
2. `probe_module(model, ...)` — the **before** trace, using the sample the spec names.
3. `GraphTransformSpec.load(...)` then `spec.validate_trace(before_trace)` — the fingerprint check.
4. `apply_graph_transforms(model, spec)`, then `DiffusionModelStruct.construct(model)`, then
   `prune_graph_transform_sources(model, spec)`. The struct is built *between* the two, exactly as
   `ptq()` does it: the attention layout resolves from `to_q`/`to_k`/`to_v`, which the prune then
   removes, so building it afterwards would leave the attention structs unresolved.
5. `probe_module(model, ...)` again — the **after** trace.
6. `quantization_facts(struct, quant_config=config.quant)` — per-node quantization metadata.

`GraphProbe` (`deepcompressor/graph/probe.py`) is what captures a trace: one forward pass recorded as
a `GraphTrace` holding every tensor's shape, dtype, producer and consumers, plus every module call
and every torch operator. A PTQ run computes the same trace, hashes it for the spec fingerprint, and
throws it away; only this exporter keeps it.

Two decisions make the emitted graph readable rather than an unnavigable transcript of every call:

**Only leaves become nodes.** The trace records every level — root, block, attention, Linear.
Emitting all of them would draw the same computation several times over, so a module call becomes a
node only when no other recorded call extends its path. The containing structure is still legible,
because a leaf's node name is its full dotted path.

**Only inter-module operators survive.** Each operator call carries the scope it ran in. One whose
scope is a leaf module is already represented by that module's node and is dropped — `F.linear`
inside a `Linear` adds nothing. What remains is what runs *between* modules: residual adds, `cat`,
`split`, `matmul`, `softmax`, `scaled_dot_product_attention`, activations. Pure plumbing (`to`,
`contiguous`, `clone`, `detach`) is dropped too.

Dropping an operator would break the chain — if `cat → contiguous → Linear` loses its middle, the
Linear's input has no producer — so a dropped operator's output is unioned into its input's
equivalence class and the edge closes back up. Only single-output operators may be folded this way:
folding a `split` or a `chunk` would union several distinct values into one and every consumer would
appear to read the whole tensor. `tests/test_graph_export.py` asserts that every non-input tensor in
both emitted graphs has a producer, and `tests/test_model_outline_flow.py` holds the same line for
the outline viewer.

Node names and op types are chosen for Netron: tensor ids become `<producer_node>/out:<k>` rather
than `tensor:0`, and standard ONNX spellings (`Gemm`, `LayerNormalization`, `Softmax`, `Concat`,
`Split`) are preferred so Netron draws its familiar icons, with the real Python class kept in a
`module_type` attribute. Types with no standard equivalent — `SplitOutputLinear`, `ConcatLinear`,
`ShiftedLinear`, `FusedQKVLinear` — keep their class names under a `deepcompressor` domain.

## Limitations

- A stale spec fingerprint is a note (`stale_spec` in the manifest, a callout at the top of
  `diff.md`), not a refusal — this is a picture, and `apply_graph_transforms` raises on its own if a
  path no longer resolves. Pass `--strict` for a hard gate. If you see the note, regenerate the spec
  with `prepare_graph_transforms(refresh=True)`.
- Models with no graph spec — those patched by `replace_fused_linear_with_concat_linear` and friends
  — get no provenance attributes, because provenance is read from the spec. The graphs still draw.
- The distribution panel in the outline viewer is a placeholder; weight and activation histograms
  need the calibration artifacts wired in.
