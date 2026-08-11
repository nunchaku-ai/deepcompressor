# Adding a Diffusion Model

DeepCompressor routes DiT models through a small plugin contract. Model-specific loading and input
preparation belong in the plugin; graph rewrites, layer selection, distributed PTQ, and cache safety
remain shared infrastructure.

## 1. Add the plugin

Create `deepcompressor/app/diffusion/models/<model>.py` and register one
`DiffusionModelPlugin` instance with `model_plugin_registry`.

Required fields and method:

- `names`: exact names or fnmatch patterns used by `pipeline.name`.
- `family`: output-directory family.
- `build_pipeline()`: return a diffusers pipeline or a bare `nn.Module`.

Use the optional hooks only for real model differences:

- `build_device()` for CPU-deferred construction.
- `extract_text_encoders()` for nonstandard encoder ownership.
- `post_build()` for model-level changes shared by PTQ and calibration collection.
- `prepare_calib_inputs()` for per-batch input conventions.
- `collect_options_class()` when drawing calibration samples needs to be told something no other
  model has an opinion about, such as where a repository is checked out. Declare a `@configclass`
  dataclass of just those options; it is parsed under `collect_<plugin>` and handed back to
  `build_calib_dataset()` and `collect_calib_samples()`. Do not add the field to `CollectConfig`,
  which holds only what every model's collection uses.
- `automatic_graph_spec_path()` when graph specs differ by model variant or some variants must retain
  the compatibility patch path.
- `dit_model_layout()`, `transformer_block_layout()`, and `feed_forward_layout()` for declarative
  module ownership and relative names that differ from the existing layouts.
- `struct_factory()` for an attention, feed-forward, block, or model topology that cannot be
  represented by those layouts. Keep that constructor in the plugin; do not add a model type branch
  to `nn/struct.py`.
- `export_spec` for backend-specific serialization, or `export_specs()` if one plugin stands in for
  several models that serialize differently.
- `default_task()` when a variant takes a control image, a mask or a source image and its name is the
  only clue that it does.

Imports for optional external repositories must stay inside plugin methods. Add the module to the
builtin module list in `models/base.py`; importing the registry itself must not require model weights.

## 2. Probe the graph

Collect at least one representative calibration sample, then generate a reviewed transform spec:

```bash
python -m deepcompressor.graph.probe \
  examples/diffusion/configs/model/<model>.yaml \
  examples/diffusion/configs/svdquant/int4.yaml \
  --sample datasets/<sample>.pt \
  --output configs/graph/<model>.graph.yaml \
  --device cuda
```

The spec fingerprint must match at PTQ time. Every applied and skipped candidate carries a reason,
and application runs a pre/post forward `allclose` gate.

## 3. Validate structure evidence

The model should declare `_repeated_blocks` or `_no_split_modules`. Compare that declaration and the
runtime execution evidence with the current struct before enabling derived structure by default:

```bash
python -m deepcompressor.graph.structure \
  examples/diffusion/configs/model/<model>.yaml \
  examples/diffusion/configs/svdquant/int4.yaml \
  --sample datasets/<sample>.pt \
  --output reports/<model>-structure.json \
  --device cuda
```

Do not switch away from a hand-written struct while the report contains block, prev, or post
differences. Use ordered `quant.layers` overrides for genuine exceptions.

## 4. Add configuration and export policy

Model YAML should contain identity, evaluation defaults, calibration batch size, and only exceptional
layer rules. Formats, recipes, and presets are selected independently:

```bash
python -m deepcompressor.app.diffusion.ptq \
  --model <model> --format nvfp4 --recipe w4a4-svd-gptq --preset accurate
```

The ordered table in `deepcompressor/app/diffusion/quant/layers.py` decides every layer on its own;
`quant.layers` rules are read after it and win. There is no second place to list a layer, so per-section
`skips` lists in a model YAML are ignored. One role has no entry in the table: if your block layout
passes `mod` or `add_mod`, or your struct assigns `mod_key` itself, then your model has modules under
`transformer_mod` and your YAML has to say what they get. Nothing else does, and without a rule they
are quantized like the body.

If the model is exported to Nunchaku, write a `ModelExportSpec` under
`deepcompressor/backend/nunchaku/specs/` and assign it to the plugin's `export_spec`. That assignment
is the whole enrolment: the converter asks the plugins what can be exported and keeps no list of its
own, so there is no second table to remember to add a line to.

The spec's `model_name_patterns` are matched against the name a checkpoint directory was saved under,
which is chosen by whoever trained it and rarely matches the pipeline name exactly. Write the patterns
that identify your family without worrying about overlapping another's: a checkpoint goes to whichever
model claims its name most specifically, so FLUX.2's `*klein*` beats FLUX.1's `*flux*` on the same
name. Two models claiming a name equally is reported as an error rather than settled silently.

Keep output key names that only some readers expect in an `OutputPolicy`, not in global string
replacements. If a spec relies on Nunchaku renaming keys as it loads, also declare
`unrenamed_output_policy` so `--no-loader-smooth-rename` has an answer for it.

## 5. Run on multiple GPUs

`quant.calib.sample_sharding` splits the calibration forward pass across ranks for all four
calibration stages: smoothing, low-rank branches, weight range search, and activation ranges. Each
rank spills its slice of a block's activations to a file shard and maps every rank's shard back, so
the search still sees the full sample set while host memory stays near one copy. Point
`DEEPCOMPRESSOR_FILE_CACHE_ROOT` at a disk that can hold one block's activations for the whole
world; the per-stage `DEEPCOMPRESSOR_<STAGE>_FILE_CACHE_DIR` variables override it individually.

Sharding requires every calibration sample to reach a block with the same auxiliary forward
arguments, which is not true for datasets that mix resolutions or sequence lengths. Such a dataset
fails with an explicit error rather than letting ranks drift apart.

Three further axes spread the search itself rather than the forward pass, and each is a plain
boolean: `quant.smooth.task_parallel` splits the smoothing candidates,
`quant.wgts.low_rank.task_parallel` splits the SVD branches, and
`quant.wgts.kernel_gptq.task_parallel` gives each key module of a block to a different rank. The
GPTQ axis is exact rather than approximate: a block's key modules are independent under GPTQ because
each builds its Hessian from its own cached input, and the whole block's inputs were captured in one
forward before any module was quantized. Every rank ends up holding all of the new weights, so the
next block's calibration forward runs through the same weights it would have on one GPU. Turning any
of these on does not change cache paths, so a run can switch between one and many GPUs and still
reuse what it already computed.

## 6. Required checks

- Plugin selection, optional dependency failure, and CPU-deferred build behavior.
- Graph pattern coverage and transform equivalence on representative inputs.
- Derived block order and prev/post roles against the current struct.
- Legacy YAML versus compact selector skip sets and cache paths.
- Single-process and multi-process PTQ consistency for each enabled parallel axis.
- Backend output key and tensor equality against the previous converter.

`ZImagePlugin` is the repository dry run: it adds registry and model-declaration support without a
model-specific patch function or copied PTQ entrypoint.

## Transformer-only variants

Plugins may return a bare `nn.Module`. This is the supported path for variants that merge adapters
before quantization and do not expose a standard diffusers pipeline. Set `skip_eval: true` unless the
plugin provides its own evaluation override.

SGFR is the in-repository example. PTQ and calibration collection use the shared entrypoints:

```bash
python -m deepcompressor.app.diffusion.ptq \
  examples/diffusion/configs/__default__.yaml \
  examples/diffusion/configs/model/sgfr.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  examples/diffusion/configs/svdquant/gptq.yaml

python -m deepcompressor.app.diffusion.dataset.collect.calib \
  examples/diffusion/configs/model/sgfr.yaml \
  examples/diffusion/configs/collect/sgfr.yaml
```

The SGFR plugin owns external-module loading, LoRA fusion, the custom image dataset, and its sampling
loop. Its cache identity includes the base snapshot and all three merged adapter specifications.
