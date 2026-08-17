# AGENTS.md

The shortest path from a fresh clone to a quantized model, plus the rules a change must not break.

## What this repository is

DeepCompressor 2 is a post-training quantization (PTQ) framework for **diffusion models** — image
and video DiTs. It is a heavily refactored fork of `mit-han-lab/deepcompressor`, keeping SVDQuant
low-rank branches, projection smoothing, GPTQ and the NVFP4/INT4 recipes, and rebuilding the
machinery around them so that a new model is a plugin rather than a fork.

**Scope.** Diffusion only. `deepcompressor/app/llm/` is inherited from upstream and still quantizes
a pipeline's text encoders, but it is not a supported target: do not add features there, and do not
take it as a model for how the diffusion side works.

**Mental model of a PTQ run.** A run builds the denoiser, optionally rewrites its graph (fusing
q/k/v, splitting fused projections) so that scale groups line up with what the kernels want, then
walks the transformer blocks one at a time. It replays each block on the activations the previous
block produced and runs up to four calibration passes over it — smoothing, low-rank branch search,
weight/activation range search, GPTQ. Each pass mutates that block's weights in place and records
what it did into a per-stage cache file (`smooth.pt`, `branch.pt`, `wgts.pt`, `acts.pt`). The
result is a fake-quantized `model.pt` plus `scale.pt`, and the caches, which make every later run
of the same configuration warm.

## Where the other documents are

| Document | Read it when |
| --- | --- |
| `README.md` | You want the why: what this fork changed relative to upstream, and what it can do. |
| `docs/architecture.md` | You are changing the framework: layers, stage IO, the layer-visit driver, memory, resume, parallel axes, what not to touch. |
| `docs/adding_a_new_model.md` | You are bringing up a model. The plugin contract, hook by hook. |
| `docs/large_models.md` | The model does not fit, or the run needs more than one GPU. |
| `docs/troubleshooting.md` | Anything failed. Indexed by the error message you actually got. |
| `docs/graph_export.md` | You need to see the tensor DAG before and after the graph transforms. |

## Environment

`pyproject.toml` is a Poetry project named **`deepcompressor-toolkit`**; the import name is
**`deepcompressor`**. Python `>= 3.10, < 4.0`, torch `>= 2.5`, diffusers `>= 0.32`.

```bash
pip install -e .
```

`poetry install --with dev` is the equivalent and is what CI runs. `onnx` is **not** a declared
dependency, and `deepcompressor/graph/export.py` imports it at module scope; install it only if you
need the ONNX graph export.

## Repo map

The layering runs one way: model structure ← calibration passes ← stage IO ← driver. A lower layer
never imports a higher one.

| Path | What lives there |
| --- | --- |
| `deepcompressor/app/diffusion/nn/struct.py` | The struct layer: what a model's blocks, attentions and feed-forwards are, and which modules carry a quantization key. Model-agnostic, test-enforced. `patch.py` beside it holds the legacy pre-graph-spec rewrites. |
| `deepcompressor/app/diffusion/nn/grouping.py` | Which key modules read the same input tensor. `iter_projection_groups` (one weight transform) and `unite_shared_inputs` (one input quantizer, one smoothing scale). Derived once, used by every pass. |
| `deepcompressor/app/diffusion/quant/` | The calibration passes: `smooth.py`, `lowrank.py`, `weight.py`, `activation.py`, `rotate.py`; `layers.py` (the ordered table that decides each layer's tier); `layer_visit.py` (the one loop every pass walks layers through); `store_setup.py`, `sample_sharding.py`, `file_cache.py`, `stage_checkpoint.py`. |
| `deepcompressor/app/diffusion/stage_io.py` | `StageArtifact` — every stage resolves its input the same way (explicit `--load-from`, then shared cache, then compute) and publishes the same way. `StageStore` carries the artifacts and the per-pass block checkpoints. |
| `deepcompressor/app/diffusion/pipeline_setup.py` | Everything from run config to a walkable model: build/target devices, placement around the blocks, the weight store, the graph transforms and their pruning. The step order is load-bearing and lives in `prepare_denoiser`. |
| `deepcompressor/app/diffusion/ptq.py` | The driver. `ptq()` orchestrates the stages; `main()` builds, quantizes, and evaluates. It should only orchestrate. |
| `deepcompressor/app/diffusion/models/` | One plugin per model family, the plugin contract in `base.py`, and the default layouts in `layouts.py`. All model-specific knowledge belongs here. `load_builtins` imports `generic`, `flux`, `qwenimage`, `flux2_klein`, `boogu`, `minimax_h3`, `zimage`; `seedvr2` is present but registers only through an explicit `import_plugin`. |
| `deepcompressor/graph/` | `probe.py` captures one forward pass as a tensor DAG; `patterns.py` discovers candidate transforms; `spec.py` serializes them with a fingerprint; `transform.py` applies them; `export.py` writes the DAG as `.onnx` for Netron; `structure.py` checks derived structure against runtime evidence. |
| `deepcompressor/nn/` | `weight_store.py` (weights as memory-mapped files with a per-stage disk overlay), `residency.py` (one block on the device at a time, including what forward hooks own), `patch/` (`ConcatLinear`, `FusedQKVLinear`, `ShiftedLinear`, `LowRankBranch`), `struct/` (the model-agnostic struct base). |
| `deepcompressor/calib/`, `deepcompressor/quantizer/`, `deepcompressor/data/` | The shared quantization science: search loops, GPTQ/RTN kernels, dtypes and scales. |
| `deepcompressor/backend/` | Export converters. `nunchaku/specs/` is where a model enrols for Nunchaku export. |
| `examples/diffusion/configs/` | The layered YAML: `__default__.yaml`, `model/`, `svdquant/`, `recipe/`, `preset/`, `collect/`, `text/`. |
| `configs/graph/` | Per-model graph transform specs (`<model>.graph.yaml`), structure reports, and exported views. |
| `tools/` | `diffusion/model_outline.py`, `diffusion/probe_fakequant.py`, `diffusion/drift.py`, `diffusion/validate_distributed_axes.py`, `graph_viewer/`. |
| `tests/` | 456 unit tests, no GPU required. |

## The end-to-end workflow

### 1. Collect a calibration dataset

Calibration replays the denoiser on recorded inputs, so those inputs have to be generated first by
running the full-precision pipeline.

```bash
python -m deepcompressor.app.diffusion.dataset.collect.calib \
  examples/diffusion/configs/model/flux2-klein.yaml \
  examples/diffusion/configs/collect/qdiff.yaml
```

Samples land in `<collect.root>/<dtype>/<pipeline.name>/<eval.protocol>/<dataset_name>/s<N>/`. The
quantization run reads `quant.calib.path`, default `datasets/{dtype}/{model}/{protocol}/{data}/s128`
— the `s128` is literal, so collecting a different number of samples means setting that path too.

### 2. Quantize

```bash
python -m deepcompressor.app.diffusion.ptq \
  examples/diffusion/configs/model/flux2-klein-9b-distilled.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  examples/diffusion/configs/svdquant/gptq.yaml \
  --save-model ./klein-nvfp4/
```

Writes `model.pt` (fake-quantized weights), `scale.pt` (export scales), and the stage caches.

### 3. Evaluate

Generation and evaluation run at the end of the same command unless `--skip-eval true` (or
`--skip-gen true`). The similarity metrics need full-precision reference images, produced by
running the model config alone with the output redirected to `eval.ref_root`:

```bash
python -m deepcompressor.app.diffusion.ptq examples/diffusion/configs/model/flux2-klein.yaml --output-dirname reference
```

### The layered YAML config system

Configuration files are **positional arguments, applied in order; a later file overrides an
earlier one**. Command-line flags override all of them. The intended stack:

| Layer | File | Holds |
| --- | --- | --- |
| Defaults | `examples/diffusion/configs/__default__.yaml` | Everything, at its default value. |
| Model | `examples/diffusion/configs/model/<model>.yaml` | Identity, evaluation protocol, calibration batch size, exceptional layer rules only. |
| Format | `examples/diffusion/configs/svdquant/{int4,nvfp4}.yaml` | Weight/activation dtypes, group shapes, scale dtypes. |
| Recipe | `examples/diffusion/configs/svdquant/{gptq,fast}.yaml`, `examples/diffusion/configs/recipe/*.yaml` | Which passes run. |
| Preset | `examples/diffusion/configs/preset/{accurate,fast}.yaml` | Search effort. |
| Your overlay | any path you write | The run-specific decisions: `resume`, memory knobs, sharding. |

Two loader (`omniconfig`) behaviours are invisible on the command line. **Every `__default__.yaml`
on the path from the working directory down to each config file is loaded first** — so passing
`svdquant/nvfp4.yaml` also pulls in `configs/__default__.yaml` and `configs/svdquant/__default__.yaml`,
and the latter is what turns smoothing and the low-rank branch on. And **every config path must
resolve under a subdirectory of the working directory**, which the loader asserts: run from the
repository root.

A compact form expands to exactly those files (`deepcompressor/app/diffusion/selectors.py`). It
requires **all four** selectors or none:

```bash
python -m deepcompressor.app.diffusion.ptq --model flux2-klein --format nvfp4 --recipe w4a4-svd-gptq --preset accurate
```

### Multi-GPU

Sample sharding and the three search-parallel axes activate from the config; the launcher is plain
`torchrun`. None of them change cache paths, so a run can move between one and many GPUs and still
reuse what it computed.

```bash
DEEPCOMPRESSOR_FILE_CACHE_ROOT=/mnt/nvme/dc-file-cache torchrun --nproc_per_node=4 -m deepcompressor.app.diffusion.ptq \
  examples/diffusion/configs/model/flux2-klein-9b.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  examples/diffusion/configs/svdquant/gptq.yaml \
  configs/large-run.yaml \
  --save-model ./out-nvfp4/
```

`configs/large-run.yaml` there is the overlay you write; `docs/large_models.md` §9 has a worked one.
The axes are `quant.calib.sample_sharding` (splits the calibration forward pass),
`quant.smooth.task_parallel`, `quant.wgts.low_rank.task_parallel` and
`quant.wgts.kernel_gptq.task_parallel`, all bit-identical to the single-rank result.

## Tests

```bash
pytest tests/
```

No GPU required. Excluding the ONNX file below, the suite is currently **456 tests plus 159
subtests, all passing, about three and a half minutes**. Get the number for your tree with
`pytest tests/ --collect-only -q | tail -1`.

`tests/test_graph_export.py` imports `deepcompressor.graph.export`, which imports `onnx` at module
scope, and `onnx` is not in `pyproject.toml`. Without it that file fails to *collect*, and a
collection error aborts the whole session — no tests run at all. Either install `onnx` or skip the
file:

```bash
pytest tests/ --ignore=tests/test_graph_export.py
```

## Verify a change before and after

Two tools answer the questions a GPU-hour would otherwise answer slowly.

**"Did I describe this model correctly?"** — the outline viewer lists every module of the denoiser,
each quantizable one carrying its quantization tier and its scale group (the modules reading one
input tensor, and therefore forced onto one smoothing scale). A layout declared wrong shows up as a
projection in the wrong group, or as a module with no configuration at all.

```bash
python -m tools.diffusion.model_outline \
  examples/diffusion/configs/model/flux2-klein.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  --output reports/klein-outline.md \
  --json tools/graph_viewer/data/flux2-klein.json
```

The `--json` payload must land in `tools/graph_viewer/data/<name>.json`, because the bundler reads
it from there and folds it into a standalone page:

```bash
python -m tools.graph_viewer.bundle_outline flux2-klein -o reports/klein-outline.html
```

**"Which module did this change hurt?"** — the fake-quant probe measures saved checkpoints
per-module and renders one page. Read its module docstring for the full option surface; the shape
is base configs, then repeatable `--checkpoint LABEL=DIR` (or `--variant LABEL=CFG` to quantize a
configuration live) and repeatable `--sample N`. Every checkpoint is measured on every sample into
one page, so comparing two settings is a dropdown rather than a rerun.

```bash
python -m tools.diffusion.probe_fakequant \
  examples/diffusion/configs/model/flux2-klein.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  --checkpoint nvfp4=runs/.../model \
  --sample 0 --sample 7 \
  --output reports/klein-probe.html
```

Every run writes a `.measurements.json` beside its report; `--redraw` rebuilds the page from it
without probing anything.

## Invariants

**The shared layers name no model.** `tests/test_diffusion_struct_construction.py` reads
`nn/struct.py`, `nn/patch.py` and `quant/{activation,lowrank,smooth,utils,weight}.py` line by line
and fails on any line matching `Flux|Boogu|Qwen|Wan|Sana|PixArt|Lumina|SD3|Klein|ZImage`,
case-insensitively, comments included. So a model branch cannot be added to the struct layer even
"temporarily". If a plugin cannot express something, the fix is a new field on a layout dataclass
in `models/base.py`, not a branch in shared code.

**The key-module enumeration is golden.** The same test builds a small instance of every supported
denoiser family and compares `named_key_modules()` against `tests/golden/struct_key_modules.json`
entry for entry. A change to which modules get quantized, or in what order, has to update that file
deliberately.

**Quantization numerics do not change.** A change is gated by a bitwise A/B: quantize the same model
with the same configuration before and after, and compare `model.pt`, `scale.pt` and the stage
caches key by key, byte by byte. The one deliberate exception in the fork's history is
`quant.calib.apply_on_device`, flag-gated for exactly that reason. The packaged equivalents are the
rank-independence tests (`tests/test_resume_rank_independent.py`,
`tests/test_diffusion_gptq_parallel.py`, `tests/test_lowrank_task_parallel.py`,
`tests/test_smooth_sample_parallel.py`) and `tools/diffusion/validate_distributed_axes.py`, which
digests tensors under `torchrun`.

**Caches and checkpoints are keyed by a configuration fingerprint.** The shared cache directory is
built from the quantization config, the shift flag, the dtype and the plugin's `cache_identity`
(`DiffusionPtqRunConfig.__post_init__`); resume checkpoints reuse the same key,
`"|".join(config.generate_dirnames())` in `build_stage_checkpoints`. A checkpoint from a different
configuration is refused rather than mixed in. Do not weaken either key to force a cache hit: a
wrong hit is silent, a miss is only slow.

## Known traps

**`quant.calib.num_workers` must be `0` in any weight-mutating run. The default is `8`.**
`DiffusionCalibCacheLoader.iter_samples` builds a `torch.utils.data.DataLoader` with
`num_workers=self.config.num_workers`, and on Linux those workers are forked, sharing the rank's
weight heap copy-on-write. Calibration then mutates weights in place — smoothing divides scales
out, GPTQ overwrites them — and every mutated page is privatized in every worker that inherited it.
The bill is one model per worker per rank. Nothing is lost by setting it to zero:
`DiffusionCalibDataset` loads every sample in its constructor, so there is no I/O left to hide.

**`quant.calib.apply_on_device` (default `true`) is what makes a warm run reproduce a cold run.**
The search loops hold each block on the device; historically the cache-replay loops ran wherever
the blocks happened to live. bf16 arithmetic is not device-invariant, so the same cached scales
applied on the host give ulp-different weights, which GPTQ amplifies into a deterministic
divergence. `build_apply_residency` (`quant/layer_visit.py`) puts the apply loop in the search
loop's residency. Set it `false` only to reproduce artifacts made by older code.

**A saved model is rebuilt, not recalibrated.** The contract is three steps, in any order: load the
weight state dict, `apply_diffusion_smooth_runtime` (`quant/smooth.py`), and
`apply_diffusion_branch_runtime` (`quant/lowrank.py`). Both appliers install runtime state only —
hooks, `in_smooth_cache_key` / `out_smooth_cache_key`, branch modules — and touch no weights,
because `model.pt` already has the scales folded in and the branch residuals subtracted. Calling
the calibration entrypoints instead folds and subtracts a second time; that used to be "corrected"
by a later `load_state_dict`, and one step out of order produced pure noise.
`tests/test_diffusion_runtime_apply.py` pins it.

**Two concurrent runs of the same configuration race on the output lock.** The output directory
path is derived entirely from the configuration, so identical-config runs resolve to one
`<dirpath>`. `OutputConfig.lock()` renames it to `<dirpath>.RUNNING`; `unlock()` renames it back if
`is_locked_by_others()` sees no other `.RUNNING` sibling. If the first job checks before the second
has created its marker, the first renames the directory away and the second's `unlock()` fails with
a bare `FileNotFoundError` after all the real work succeeded. Give one job a different
`output.dirname`. The same race is why only rank 0 unlocks under `torchrun`.

## Where to look when X fails

`docs/troubleshooting.md` is indexed by error message. These are the guards that produce the good
errors — if you are adding a pass, add guards like them rather than letting a bad input travel.

| Guard | Raised when | What it means |
| --- | --- | --- |
| `_assert_branches_are_covered` (`quant/lowrank.py`) | A loaded `branch.pt` does not name every branch this block wants | The cache was written against a different model structure. Loading a cache skips collecting activations, so the uncovered branches have nothing to calibrate from; the old symptom was `eval_inputs should not be None` several frames away. Regenerate the branch cache. |
| `_assert_quantizers_are_covered` (`quant/weight.py`) | A loaded `wgts.pt` covers some but not all of a block's weights | Those weights would stay in full precision with nothing raised. All-missing is allowed — that is a block this configuration does not quantize. Regenerate the weight cache. |
| `_check_fuse_setting` (`quant/smooth.py`) | The smooth cache's `proj.fuse_when_possible` differs from the run's | The scales are not interchangeable between the two settings. Recalibrate or match the setting. A `ValueError`, not an assert, so it survives `-O`. |
| `_assert_same_layer_kwargs` (`quant/sample_sharding.py`) | Ranks disagree on a layer's auxiliary forward kwargs | Sample sharding requires every sample to reach a block identically; a dataset mixing resolutions or sequence lengths does not. Disable `quant.calib.sample_sharding` for it. |
| `report_unkeyed_modules` (`quant/utils.py`) | Always, as a warning before quantization | Lists the `nn.Linear`/`nn.Conv2d` modules no quantization key reaches, largest first. Often deliberate (first and last projections). If something you expected is on the list, the ordered table in `quant/layers.py` has no entry for its role — add a `quant.layers` rule. The usual case is `transformer_mod`. |

## Adding a new model

`docs/adding_a_new_model.md` is the contract. The short version: write one plugin under
`deepcompressor/app/diffusion/models/`, register it with `model_plugin_registry`, add its module to
the builtin list in `models/base.py`, declare only the layouts that differ from the defaults, and
keep optional third-party imports inside plugin methods so importing the registry never requires
model weights. Then probe the graph (`python -m deepcompressor.graph.probe`), check the derived
structure (`python -m deepcompressor.graph.structure`), and read the plugin back through the
outline viewer before spending a GPU-hour on it.
