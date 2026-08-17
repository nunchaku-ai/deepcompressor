# Troubleshooting

Every entry below is a failure the code raises deliberately, or an operational failure whose
mechanism is in the code. Quoted strings are the ones the source emits; search for the words you
saw.

| Symptom | Section |
| --- | --- |
| `No diffusion model plugin registered for`, `Ambiguous diffusion model plugins for`, `requires unavailable modules`, `Compact diffusion CLI requires all selectors`, `Selector config not found`, `Unknown quantization format` / `preset` / `recipe`, `requires a GPTQ configuration`, `Output activation quantization is not supported yet.`, `weight_store_checkpoint is set but weight_store_scratch is not`, `no safetensors shards in`, `ignoring the store`, `offload_layers is set but no plugin describes the blocks of`, `checkpoint tensor ... differs from the loaded parameter`, `Graph fingerprint mismatch for`, a bare `FileNotFoundError` at the very end of a run that succeeded | [Setup and configuration](#setup-and-configuration) |
| `the loaded low-rank branch cache does not cover`, `eval_inputs should not be None when objective is OutputsError`, `the weight quantizer settings cover N of M weights`, `the smooth cache was written with proj.fuse_when_possible=`, `the smooth cache has no scale for`, `was written for a different configuration`, `the checkpoint holds a ... weight for`, `is not supported for smoothing`, `Smoothing the attention scores is not implemented yet`, `Missing low-rank branch state for`, `was grouped with ... but was assigned a different input` | [During calibration](#during-calibration) |
| Host RSS grows to several times the model size; device or host OOM; a disk fills with shards | [Memory and OOM](#memory-and-oom) |
| `received different forward keyword arguments on different ranks`, `Dataset fingerprints differ across ranks`, `disagree on the key modules of block`, `task parallelism cannot republish it`, `Duplicate task results` | [Distributed runs](#distributed-runs) |
| A rebuilt or loaded model generates noise; a warm run differs from a cold one; `not covered by any quantization key and will stay in full precision` | [Results look wrong](#results-look-wrong) |
| `ModuleNotFoundError: No module named 'onnx'`, a stale spec fingerprint from the exporter | [Tests and tooling](#tests-and-tooling) |

## Setup and configuration

### The run cannot resolve a model, a config or a recipe

- `No diffusion model plugin registered for <name>` — `pipeline.name` matched no plugin's `names`
  patterns (`deepcompressor/app/diffusion/models/base.py`): misspelled, or the plugin module is not
  in the builtin list in `models/base.py`. `Ambiguous diffusion model plugins for <name>: <plugins>`
  means two plugins claim it with equal specificity; narrow one pattern.
- `Plugin <PluginName> requires unavailable modules: <names>` — the plugin declares `requires` and
  `importlib.util.find_spec` cannot find one. Install the external repository it needs.
- `Compact diffusion CLI requires all selectors; missing: <names>` — `--model`, `--format`,
  `--recipe` and `--preset` are all-or-nothing (`deepcompressor/app/diffusion/selectors.py`). Pass
  explicit YAML paths for part of the set. `Selector config not found: <path>` means one selector
  expanded to a file that does not exist under `examples/diffusion/configs/`.
- `Unknown quantization format` / `preset` / `recipe` — `format` must be `int4` or `nvfp4`, `preset`
  `accurate` or `fast`, `recipe` one of `w4a4-svd-gptq`, `w4a4-gptq`, `w4a16-gptq`, `bf16`
  (`deepcompressor/app/diffusion/quant/config.py`).
- `Recipe <recipe> requires a GPTQ configuration` — a `gptq` recipe without
  `quant.wgts.kernel_gptq`. The compact CLI adds `examples/diffusion/configs/svdquant/gptq.yaml`;
  hand-written config stacks must include it.
- `Output activation quantization is not supported yet.` — `quant.opts` is enabled and has no
  implementation. Leave it disabled.

### `quant.calib.weight_store_checkpoint is set but weight_store_scratch is not`

The store needs both: a read-only directory of the denoiser's original safetensors shards, and a
scratch directory for the per-stage overlays (`deepcompressor/app/diffusion/quant/store_setup.py`).
Two neighbours:

- `no safetensors shards in weight_store_checkpoint '<dir>'` — point it at the `transformer/`
  subdirectory of the model snapshot, not at the snapshot root.
- The store **requires `quant.calib.offload_layers`**. Without it the run does not fail; it logs
  `quant.calib.weight_store_checkpoint is set but offload_layers is not; ignoring the store` and
  continues with the store disabled. On-device parameters are not file-backed views, so a restore
  would skip them and the store would pay for nothing.

### `quant.calib.offload_layers is set but no plugin describes the blocks of <model>`

Full text ends `without them there is nothing to stream and the model would run on the host`
(`_place_denoiser`, `deepcompressor/app/diffusion/pipeline_setup.py`). Offloading moves everything
that is not a transformer block to the device once and streams the blocks one at a time; with no
declared blocks the whole model would stay on the host and every forward would run there. Give the
plugin a `dit_model_layout()` naming the block stack, or have the model declare `_repeated_blocks` /
`_no_split_modules` (`docs/adding_a_new_model.md`).

### `checkpoint tensor <name> differs from the loaded parameter; the store would silently revert whatever changed it`

`WeightStore.attach(..., verify=True)` compares each view against the loaded parameter before
swapping (`deepcompressor/nn/weight_store.py`). It fires when the shards in
`weight_store_checkpoint` are not the weights the loader actually produced — a resumed fine-tune, an
adapter merged after load, a checkpoint edited in place. A dtype or shape mismatch does *not* fire
it: those parameters are reported as skipped and left resident. Point the store at the shards the
pipeline really loaded.

### `Graph fingerprint mismatch for <model>: expected <a>, got <b>`

The reviewed graph transform spec is pinned to the traced graph it was written against
(`deepcompressor/graph/spec.py`). The model, its version, or its patches changed since the spec was
probed. Re-run `python -m deepcompressor.graph.probe` and review the new spec.

### `FileNotFoundError` from `os.rename` at the very end of a run that otherwise succeeded

There is no deepcompressor message for this one — a bare `FileNotFoundError` out of
`OutputConfig.unlock` (`deepcompressor/utils/config/output.py`), raised after all the real work and
all the saving completed.

The output directory is a lock. `lock()` renames `<dirpath>` to `<dirpath>.RUNNING` and creates
`<job>-<timestamp>.RUNNING` inside it. `unlock()` renames the job directory back and, if
`is_locked_by_others()` sees no other `.RUNNING` sibling, renames `<dirpath>.RUNNING` back to
`<dirpath>`. Two jobs with the same configuration resolve to the same `<dirpath>`. If the first
job's `is_locked_by_others()` check runs before the second job created its `.RUNNING` directory, the
first job renames `<dirpath>.RUNNING` away and the second job's `unlock()` then renames a path that
no longer exists.

Do not run two identical-config jobs against the same output root concurrently; give one a
different `output.dirname`. The same race is why only rank 0 unlocks under `torchrun` — see the
comment in `deepcompressor/app/diffusion/ptq.py`: `All torchrun workers share the same output lock.
Only rank 0 owns it; allowing every rank to rename the directory races and can mask the original
failure with FileNotFoundError.`

## During calibration

### `the loaded low-rank branch cache does not cover N of M branches in this block`

Full text ends `It was written against a different model structure, and there are no activations to
calibrate the rest from because loading a cache skips collecting them. Regenerate the branch cache
for this configuration.` (`_assert_branches_are_covered`,
`deepcompressor/app/diffusion/quant/lowrank.py`).

Loading `branch.pt` takes the fast path: branches are applied from the cache without collecting any
activations, which is valid only while the cache names every branch this configuration wants. A
cache written before a graph transform fused something differently, or before the model gained a
projection, covers most branches and misses a few — and the missed ones fall through to a
calibration with nothing to calibrate on. Without this guard what reaches the user is
`eval_inputs should not be None when objective is OutputsError` from
`deepcompressor/calib/search.py`, several frames away, pointing at the calibrator instead of the
cache. Delete `branch.pt` for this configuration and let the run regenerate it.

### `the weight quantizer settings cover N of M weights in this block, missing <names>`

Full text ends `Those weights would be left in full precision without anything being raised.
Regenerate the weight quantizer cache for this configuration.` (`_assert_quantizers_are_covered`,
`deepcompressor/app/diffusion/quant/weight.py`).

The same staleness with a quieter consequence: quantization tasks are built from the names `wgts.pt`
holds, so a module the cache does not mention produces no task, raises nothing, and ships in bf16.
Partial coverage is the error; *zero* coverage is not, because a block this configuration does not
quantize at all is a decision rather than a gap. Regenerate `wgts.pt`.

### `the smooth cache was written with proj.fuse_when_possible=<x>, but this run sets <y>`

Full text ends `the scales are not interchangeable. Recalibrate, or match the setting.`
(`_check_fuse_setting`, `deepcompressor/app/diffusion/quant/smooth.py`). Fusing changes which
modules share a scale, so a scale searched under one setting is meaningless under the other. It is a
`ValueError` rather than an assertion on purpose, so it survives `-O`.

`the smooth cache has no scale for <cache_key>` is the same problem one level down: the runtime
application expects the cache to name every smoothed group, and a missing key means the cache
predates a structural change. Recalibrate smoothing.

### `the checkpoint in <dir> was written for a different configuration (<recorded>, this run is <current>)`

Full text ends `Resuming would mix results from two quantizations. Point --resume-dir somewhere
else, or delete it.` (`StageCheckpoint._read_manifest`,
`deepcompressor/app/diffusion/quant/stage_checkpoint.py`).

Block-level resume writes one directory per pass under `resume:`, each with a `manifest.json`
carrying a fingerprint. That fingerprint is `"|".join(config.generate_dirnames())` — the same cache
key the configuration already computes for its stage files (`build_stage_checkpoints`,
`deepcompressor/app/diffusion/stage_io.py`) — so anything that changes the cache path also
invalidates the resume directory. Use a fresh `resume:` directory per configuration. The checkpoint
deliberately holds no rank, so a 4-rank checkpoint *is* resumable by a 2-rank run of the same
configuration.

`_restore_block_weights` (`quant/weight.py`) adds two, both meaning the resume directory belongs to
another model: `the checkpoint holds a <shape> weight for <module>, but the module is <shape>; the
model is not the one it was written for`, and `the checkpoint holds N weights for this block but M
were restored`.

### Smaller guards on this path

- `Module <name> is not supported for smoothing` — smoothing handles `nn.Linear` and `nn.Conv2d`
  only. Exclude the key with a `quant.layers` rule, or fix the plugin layout that put it in a
  projection group.
- `Smoothing the attention scores is not implemented yet` — `quant.smooth.attn` is enabled and has
  no implementation. Disable it.
- `Missing low-rank branch state for <module_name>` — a task's result never came back from the shard
  gather (`quant/lowrank.py`). An internal invariant of the distributed branch search, not a stale
  cache; capture the full log with the rank assignments.
- `<module> was grouped with <other> but was assigned a different input`
  (`deepcompressor/app/diffusion/nn/grouping.py`) — two modules in one projection group that the
  struct says read different tensors. A plugin layout bug: check `attention_layout()`,
  `feed_forward_layout()` and `input_group_id` for the block type named.

## Memory and OOM

### Host RSS grows to several times the model size during a weight-mutating pass

Set `quant.calib.num_workers: 0`.

The calibration `DataLoader` is built with `num_workers=self.config.num_workers`
(`deepcompressor/app/diffusion/dataset/calib.py`), which defaults to `8`, as does
`examples/diffusion/configs/__default__.yaml`. PyTorch's default worker start method is `fork`, so
each worker inherits the parent's address space copy-on-write — including the weight heap.
Calibration then mutates weights in place: smoothing folds scales into them, GPTQ overwrites them.
Every mutated page is privatized in each live worker, so the resident weights can be paid for many
times over. `README.md` states the same rule:
`num_workers: 0  # forked loader workers + weight mutation = COW memory explosion`.
Calibration reads a small cached dataset; zero workers costs almost nothing.

### The model does not fit

`quant.calib.offload_layers: true` keeps the blocks on the host and brings one at a time to the
device; everything that is not a block is moved once. It costs a transfer per layer per pass, which
is why it is off by default. If host memory is the constraint instead, add the weight store
(`weight_store_checkpoint` + `weight_store_scratch`, which require `offload_layers`): parameters
become memory-mapped views of the original shards, and each mutated layer is written to a per-stage
overlay after its visit and mapped back, so a rank's private weight memory is one block rather than
one model.

### A disk fills with activation shards

With `sample_sharding`, every rank spills its slice of a block's activations to a file shard.
`DEEPCOMPRESSOR_FILE_CACHE_ROOT` chooses where (default `.tmp` in the working directory); the
per-stage `DEEPCOMPRESSOR_<STAGE>_FILE_CACHE_DIR` variables override it individually
(`deepcompressor/app/diffusion/quant/file_cache.py`). Point it at a disk that can hold one block's
activations for the whole world size.

## Distributed runs

### `Layer <name> received different forward keyword arguments on different ranks`

Full text ends `Sample sharding requires every calibration sample to share them; disable
quant.calib.sample_sharding for this dataset.` (`_assert_same_layer_kwargs`,
`deepcompressor/app/diffusion/quant/sample_sharding.py`).

Every rank calibrates from the same gathered activations, but the auxiliary forward arguments are
taken from each rank's *first local sample*. A dataset that mixes resolutions or sequence lengths
gives different ranks different masks, rotary tables or embeddings, and the models drift apart
silently. The kwargs are fingerprinted with SHA-256 — tensors by shape, dtype and bytes; opaque
objects by type name, because `repr` embeds per-process addresses — and compared across ranks. Make
the calibration dataset homogeneous, or set `quant.calib.sample_sharding: false`.

### The ranks disagree about something

- `Dataset fingerprints differ across ranks: <details>` (`assert_same_dataset_fingerprint`,
  `deepcompressor/app/diffusion/dist.py`) — rank-local sharding assumes every rank enumerates the
  identical dataset, and the fingerprint covers the sample count and each file's absolute path and
  size. Usual cause: the calibration directory is on per-node local storage.
- `Rank X and rank Y disagree on the key modules of block <name>`, ending `GPTQ task parallelism
  requires an identical module list on identical device types on every rank.`
  (`deepcompressor/app/diffusion/quant/weight.py`) — ranks that disagree would broadcast in
  different orders and hang, so it is surfaced first. Check that every rank loaded the same model
  and applied the same graph transform spec.
- `Quantized weight for <name> is <shape> <dtype>, but the module holds <shape> <dtype>; task
  parallelism cannot republish it` — every rank must end up holding all of the new weights, because
  the next block's calibration forward runs through them.
- `Duplicate low-rank branch task results` / `Duplicate task results from rank <rank>`
  (`quant/lowrank_parallel.py`, `dist.py`) — two ranks claimed the same task. An internal invariant
  of task assignment; report it with the world size and the parallel axes enabled.

## Results look wrong

### A rebuilt or loaded model generates noise

The rebuild contract is exactly three steps, in any order:

1. load the weight state dict;
2. `apply_diffusion_smooth_runtime(model, config, smooth_cache)`
   (`deepcompressor/app/diffusion/quant/smooth.py`);
3. `apply_diffusion_branch_runtime(model, config, branch_state_dict)`
   (`deepcompressor/app/diffusion/quant/lowrank.py`).

Both appliers install runtime state only — hooks, `in_smooth_cache_key` / `out_smooth_cache_key`
attributes, branch modules — and touch no weights, because the saved weights already have the
scales folded in and the branch residuals subtracted. Re-running the calibration appliers instead
(`smooth_diffusion`, or `apply_low_rank_branch_task` with `subtract=True`) folds and subtracts a
second time. Historically that was "corrected" by a later `load_state_dict` overwriting the
doubly-applied weights — an ordering dependence that produced pure noise whenever it was violated,
and the reason the runtime appliers exist. If you wrote your own load path, check that it calls
these two and not the calibration entrypoints.

### A cache-warm run does not reproduce the cache-cold run

Check `quant.calib.apply_on_device`. It defaults to `True`
(`deepcompressor/app/diffusion/dataset/calib.py`).

Historically the cache-replay ("apply") loops ran wherever the blocks happened to live — the host,
under offloading — while the search loops hold each block on the device. bf16 arithmetic is not
device-invariant, so the same cached scales applied on a different device give ulp-different
weights, which GPTQ amplifies into a deterministic divergence between a cold run and the warm run
replaying its caches. With `apply_on_device` set, an apply loop holds each block on the device
exactly as the search loop does, and a cache-warm run converges bitwise to the cache-cold run that
wrote the cache (`build_apply_residency`, `deepcompressor/app/diffusion/quant/layer_visit.py`).

### `N weighted module(s) are not covered by any quantization key and will stay in full precision (X.XM parameters): <names>`

A warning logged once before quantization starts (`report_unkeyed_modules`,
`deepcompressor/app/diffusion/quant/utils.py`, called from `deepcompressor/app/diffusion/ptq.py`). A
module is quantized because a key names it; an `nn.Linear` or `nn.Conv2d` that no key reaches
produces no setting, no hook and no log line, and ships in bf16.

This is often deliberate — the first and last projections usually are — so it is a warning, not an
error. Read the list. If a module you expected to be quantized is on it, the ordered table in
`deepcompressor/app/diffusion/quant/layers.py` has no entry for its role; add a `quant.layers` rule.
The common case is `transformer_mod`: if your block layout passes `mod` or `add_mod`, nothing in the
table decides those modules and your model YAML has to say what they get.

## Tests and tooling

### `tests/test_graph_export.py` fails to import: `No module named 'onnx'`

`deepcompressor/graph/export.py` imports `onnx` at module scope, and `onnx` is not among the
dependencies declared in `pyproject.toml`. The ONNX export is a debugging view
(`docs/graph_export.md`), not part of quantization, so the package is optional. Install `onnx` to
run that test and the exporter, or deselect the file.

### The graph exporter reports a stale spec fingerprint

`python -m deepcompressor.graph.export` notes a stale fingerprint on the output rather than failing;
`--strict` will `Fail on a stale spec fingerprint instead of noting it`. PTQ itself always fails on
the mismatch — see `Graph fingerprint mismatch for` above.
