# Architecture

This document is for changing DeepCompressor, not for running it. It answers one question: if you
need to change X, which file do you open, and what else does that touch. `docs/adding_a_new_model.md`
covers the one extension that has a recipe of its own; everything else is here.

The shape of the system follows from one fact about post-training quantization of a DiT: the work is
a walk over transformer blocks, one block at a time, and quantizing a block reads nothing outside it.
Every layer below exists to keep that walk in one place.

## 1. The layers

```
  driver            app/diffusion/ptq.py, app/diffusion/pipeline_setup.py
                    builds the model, decides paths, calls the passes in order
      |
      v
  stage persistence app/diffusion/stage_io.py, app/diffusion/quant/stage_checkpoint.py
                    where a stage's result comes from and where it goes
      |
      v
  calibration       app/diffusion/quant/{rotate,smooth,lowrank,weight,activation}.py
  passes            over app/diffusion/quant/layer_visit.py -- the one block loop
      |
      v
  model structure   app/diffusion/nn/struct.py, app/diffusion/nn/grouping.py
                    what a block contains, which modules share an input
      |
      v
  plugins           app/diffusion/models/*.py -- answer questions, never ask any
```

Dependencies point downward and nowhere else. `struct.py` does not import a pass; a pass does not
import `ptq.py`; nothing below the driver knows about the output directory.

The rule that makes this hold is that **the struct layer and the calibration passes are
model-agnostic**. A block's topology is a question the struct asks and the plugin answers -- through
`input_group_id`, `eval_target` and `merge_input_group` on the structs, and through the layout
dataclasses in `models/base.py`. The name of a model never appears in the shared code.

That is enforced, not merely intended. `tests/test_diffusion_struct_construction.py::StructVocabularyTest`
greps `nn/struct.py`, `nn/patch.py` and `quant/{activation,lowrank,smooth,utils,weight}.py` for a
regex of model names and fails on any hit. A model-specific branch in shared code is a test failure,
so the fix is a plugin hook, not an `if`.

`nn/grouping.py` is where the passes agree with each other. Every pass needs the same fact -- which
key modules read the same input tensor -- and deriving it separately in each pass is how they drifted
apart. `iter_projection_groups` partitions `named_key_modules` once, so every key module lands in
exactly one group; `unite_shared_inputs` collapses the groups that read one tensor. Smoothing takes
one scale per group, activation quantization one quantizer, the low-rank branch one shared `a` matrix,
GPTQ one cached input.

## 2. The life of a PTQ run

`main()` in `app/diffusion/ptq.py` prepares the model; `ptq()` quantizes it.

1. **Build and place** -- `pipeline_setup.prepare_denoiser`. The order there is load-bearing and
   deliberately not a recipe to follow: whether patches are applied at build time depends on whether
   a graph transform will run, the transform runs inside `residency.streaming` because the blocks may
   live on the host, and the sources a transform subsumed are pruned afterwards. Each step changes
   which modules exist and what they are called, and the caches are keyed on the configuration rather
   than on the model, so a caller who prepared the model slightly differently loads a cache written
   for a different set of modules. With `quant.calib.offload_layers`, `_build_device` builds on the
   host and `_place_denoiser` moves everything that is *not* a transformer block to the device;
   `attach_weight_store` runs immediately after placement, while the blocks are still on the host.
2. **Graph transforms** -- `apply_configured_graph_transforms`, optional, driven by `--graph-spec` or
   the plugin's `automatic_graph_spec_path`. See `docs/graph_export.md`.
3. **Rotation** -- `quant/rotate.py`, when `config.enabled_rotation`. Hadamard transforms on input
   channels and a shared head rotation on v/o projections. Mutates weights in place and persists
   nothing: it is a function of the configuration, so a later run recomputes it.
4. **Smoothing** -- `quant/smooth.py`. One scale per input tensor, searched per block; folded into the
   weights where an absorber exists, hooked onto the input otherwise. Produces `smooth.pt`.
5. **Block Hadamard rotation** -- `quant/rotate.py::rotate_diffusion_weights`, when
   `config.wgts.enabled_rotation`. A different mechanism from step 3: for each included module every
   `G`-wide block of input channels is rotated by the same Hadamard, `W <- W M` folded once here and
   `x <- x M` by a pre-hook that sits after the smoothing hook and before the branch. Its own stage,
   between smoothing and the snapshot, so that everything after it -- the snapshot, the branch and
   range searches, GPTQ, and the warm paths that replay a cached branch onto the weight -- reads the
   rotated basis; the Hessian GPTQ builds from the cached inputs is already `M^T H M`. Produces
   `rotate.pt`, one record per module (`group_size`, optional `signs`), regenerated from
   which `M` is rebuilt; no matrix is stored. Refused for NVFP4, where it measures worse (`docs/rotation_stage.md` §2).
6. **Original-weight snapshot** -- `quant/memory.py::collect_activation_orig_weights`, taken only when
   activation quantization needs an unquantized reference and no `acts` cache exists. Also fills
   `probe_weights` -- after smoothing and the rotation, because both are exact and the weight
   quantizer's error is the distance from the weight it actually quantized, not from the one the
   checkpoint shipped.
7. **Low-rank branches** -- `weight.py::calibrate_diffusion_low_rank_branches` over
   `quant/lowrank.py`. One pass, complete on its own. Produces `branch.pt`.
8. **Weight range calibration** -- `weight.py::calibrate_diffusion_weight_quantizers`. Settles each
   quantizer's range and changes nothing in the model. Produces `wgts.pt`.
9. **Weight quantization** -- `weight.py::apply_diffusion_weight_quantization`. The pass that replaces
   weights, running GPTQ where enabled. It cannot be merged with either pass above: a block is
   quantized on activations that came through the blocks already quantized before it.
10. **Activation quantization** -- `quant/activation.py`. Produces `acts.pt` and registers the input
    and output quantizer hooks.

Steps 7-9 are the three phases of one call, `quantize_diffusion_weights`. When `--load-from` holds a
`model.pt`, steps 7-9 are replaced by `load_diffusion_weights_state_dict` (see section 8).

| File | Written by | Holds | Path |
| --- | --- | --- | --- |
| `smooth.pt` | smoothing | scales, keyed by group name, plus `proj.fuse_when_possible` | `StageArtifact` |
| `rotate.pt` | block Hadamard rotation | per-module `{kind, group_size, signs}` records | `StageArtifact` |
| `branch.pt` | low-rank | per-module `a`/`b` factors | `StageArtifact` |
| `wgts.pt` | range calibration | weight quantizer settings | `StageArtifact` |
| `acts.pt` | activation quantization | activation quantizer settings | `StageArtifact` |
| `model.pt` | `ptq()` directly | `model.module.state_dict()`, quantized | `save_dirpath`, `save_model` only |
| `scale.pt` | `ptq()` directly | the scales the exporter reads | `save_dirpath`, `save_model` only |

`model.pt` and `scale.pt` go through `atomic_torch_save` at the call site, not through the artifact
protocol: they are a run's output, not a cacheable stage result.

## 3. The stage IO protocol

`app/diffusion/stage_io.py` holds one protocol used by all four cached stages. `StageStore` is built
once in `ptq()` from the path decisions made there; `store.artifact(noun, stage)` yields a
`StageArtifact` with three methods and three locations.

| Location | Config | Role |
| --- | --- | --- |
| explicit load dir | `--load-from` → `load_path` | preferred input, never written |
| shared cache | `config.cache.path` / `config.cache.dirpath` | input second, output when writable |
| run save dir | `save_dirpath` | output only, what this run publishes |

- `resolve(dist)` -- the explicit path if it exists, else the cache path if it exists, else `""`.
  Existence is decided on rank 0 and broadcast (`DistributedPtqContext.path_exists`), so ranks cannot
  take different branches.
- `store(obj)` -- writes into the shared cache, and only there. A no-op when there is no cache path or
  when `cache_read_only` is set, which non-main ranks always are.
- `publish(obj, load_from)` -- puts the artifact into the run's save directory. **A symlink whenever
  `load_from` is non-empty and `copy_on_save` is off**; a full copy otherwise. The link is relative to
  `save_dirpath` (`_link_cache_file`), and an existing link to the same file is accepted rather than
  an error. So a run that loaded from a cache publishes a pointer to that cache, and a run that
  computed a result publishes a pointer to what `store` just wrote -- a copy only happens when there
  is no file to point at, or when the caller asked for one.

The deliberate per-stage differences stay at the `ptq()` call sites, not in the protocol: the
`DEEPCOMPRESSOR_PTQ_STAGE=branch` gate that stops after branches, and activation quantization's
`needs_acts_quantizer_cache` condition.

## 4. The layer visit driver

`app/diffusion/quant/layer_visit.py::iter_layer_activations` is the single loop every calibration pass
walks its blocks through. A pass supplies `needs_inputs_fn`, a `cache_prefix` naming the stage, and
gets back `(layer_name, (layer, layer_cache, layer_kwargs))` per block. Everything that has to happen
around a block visit -- residency, sharding, the weight-store commit -- happens here once, which is
why one setting covers all the passes.

**Residency.** `build_layer_residency` returns `ModuleResidency(dist.device, enabled=config.calib.offload_layers)`
from `deepcompressor/nn/residency.py`. Held modules stay on the device for the whole visit, so a pass
that runs a block over every cached batch pays the transfer once; disabled, every method is a no-op,
so no caller branches on whether streaming is on. Two things there are easy to break: `move_module`
also moves what a module's *hooks* own -- a low-rank branch is registered via `as_hook()` and is never
a child module, so a plain `.to` would leave it behind -- and it does so under `DisableTorchFunction`,
so a graph probe does not see residency moves as operators. `build_apply_residency` is the variant for
cache-replay loops: with `quant.calib.apply_on_device` an apply loop holds each block on the device
exactly as the search loop does, which is what makes a cache-warm run converge bitwise to the
cache-cold run that wrote the cache.

**Sample sharding.** With `quant.calib.sample_sharding` and live collectives
(`sample_sharding.py::sample_sharding_enabled`), each rank runs the calibration forward on its own
slice, spills the slice to a file shard (`file_cache.py`), all-gathers the shard metadata and maps
every rank's shard back. Each rank then sees the full activation set at roughly the host cost of one
copy. Before yielding, `_assert_same_layer_kwargs` fingerprints the auxiliary forward arguments and
refuses a dataset whose ranks disagree -- mixed resolutions or sequence lengths -- because the models
only stay in step if those match. The layer directory is removed after each visit and the whole cache
directory in a `finally`; `DEEPCOMPRESSOR_FILE_CACHE_ROOT` sets the root and
`DEEPCOMPRESSOR_<STAGE>_FILE_CACHE_DIR` overrides one stage.

**The commit.** After each yield, `store_setup.py::_commit_layer` releases the layer from the device,
writes it to this stage's overlay (main process only), barriers, refreshes and restores the layer to
views of what was just written. See section 5.

`sample_sharding.py` and `store_setup.py` were split out of one module; `sharding.py` remains as a
re-export shim for the six public names. Import from the three modules directly.

## 5. Memory architecture

`deepcompressor/nn/weight_store.py` keeps the checkpoint where it already is -- on disk -- and gives
the passes a window onto it. Without it, N ranks each hold a private anonymous copy of the whole model
because the loader copies safetensors tensor by tensor.

| Operation | What it does |
| --- | --- |
| `attach` | swap a module's parameters for memory-mapped views; the loader's copies are freed. `verify=True` refuses a checkpoint that is not the one the loader loaded |
| `materialize` | clone one layer's views into private memory ahead of a pass that rewrites them |
| `writeback` | persist a mutated layer to a per-stage scratch file, written whole and renamed into place |
| `restore` | swap a layer back to views of the *newest* on-disk version, freeing the private copy |

The overlay is a stack of transparencies: the original checkpoint at the bottom, one scratch directory
per stage above it in run order, and a tensor resolves to the topmost file that has it (`refresh`
rebuilds the index from file headers, not tensors, and drops a cached mapping whose inode changed --
which is how a rank notices another rank's writeback). Nothing is ever written to the original
checkpoint, so any prefix of the pipeline can be re-run by deleting scratch directories. Mappings are
`MAP_PRIVATE`, so even an unmaterialized write privatizes a page rather than corrupting the file.

The store composes with residency rather than replacing it. `build_weight_store` returns `None` unless
`quant.calib.offload_layers` is on, because on-device parameters are not views and `restore` skips
them. `restore` is also what keeps residency's round trips from slowly privatizing the model: a block
moved to the device and back would otherwise return as a fresh anonymous copy.

**Commit after every visited layer, unconditionally.** `_WEIGHT_STORE_STAGES` in `store_setup.py` is
`("smooth", "lowrank", "wgts-range", "gptq")` -- the `cache_prefix` of every pass that iterates layers,
whether or not that pass mutates weights. The reason is stated in the code: a commit writes the layer
as this pass saw it and restores to exactly that file, so a restore can never resolve to a version
older than what is in memory. It otherwise would, whenever an earlier mutating pass took a
load-from-cache path that bypasses the iterator and left the overlay behind the model -- which is how
the first A/B run silently lost its smoothing scales. The activation pass uses `cache_prefix="acts"`,
which is not a store stage, so its visits commit nothing; it does not mutate weights. A pass that
replays a block *after* yielding it (`replay_after_yield`, used by GPTQ under
`quant.calib.replay_quantized`) cannot commit at all, because the mutation happens after the commit
point; `iter_layer_activations` disables the store for that pass and warns.

## 6. Resume

`app/diffusion/quant/stage_checkpoint.py`. A pass over the blocks takes hours and, until the last
block, produces nothing that outlives the process. `StageCheckpoint` writes what each block produced
as it finishes.

- **Per-block records.** One `.pt` per block, keyed by module name and holding no rank, so a
  checkpoint written by a four-rank run is readable by a two-rank run. Only the main process writes,
  and what it writes is the already-merged result.
- **Manifest after file, never before.** A crash between the two leaves a block file no manifest
  mentions, which the next run recalculates -- wasteful and correct. The other order would promise a
  file that is absent or half-written.
- **Fingerprint guard.** `build_stage_checkpoints` in `stage_io.py` uses `config.generate_dirnames()`
  -- the same key the cache paths are built from -- so the two cannot drift apart. A manifest whose
  fingerprint differs raises rather than resuming.

Wired through the run config's `resume:` field (`DiffusionPtqRunConfig.resume` → `ptq(resume_dirpath=)`).
One directory per pass: `smooth`, `lowrank`, `wgts-range`, `gptq`. What a skipped block still costs
differs by pass, and that is the part worth knowing before changing one:

| Pass | On a skipped block |
| --- | --- |
| `smooth` | reloads the scale and reapplies it -- the blocks after it must see smoothed activations |
| `lowrank` | reloads and reattaches the branches, for the same reason |
| `wgts-range` | skipped outright; nothing here changes the model. If the checkpoint covers every layer, the calibration forward is skipped too |
| `gptq` | restores the saved quantized weights (`_restore_block_weights`), because later blocks are calibrated through them. Its records hold weights, not settings -- this pass replaces what it would recompute from |

## 7. Parallel axes

One axis divides the forward pass; three divide a search. All four are plain booleans, and turning any
of them on does not change cache paths, so a run can switch between one and many GPUs and reuse what
it already computed.

| Axis | Config | Splits | Claim |
| --- | --- | --- | --- |
| sample sharding | `quant.calib.sample_sharding` | calibration samples across ranks, for all four calibration passes | every rank still searches over the full sample set; the shards are gathered before the search runs |
| smoothing | `quant.smooth.task_parallel` | candidates, or samples | reconciled: the sample axis sums the error so every rank holds the same winner; the candidate axis all-gathers each rank's best and re-runs the comparison |
| low-rank | `quant.wgts.low_rank.task_parallel` | SVD branch groups, or samples | reconciled: task shards are disjoint and merged; the sample axis sums an error that is a sum over samples, so every rank picks the same branch and stops on the same iteration |
| GPTQ | `quant.wgts.kernel_gptq.task_parallel` | a block's key modules, one rank each | **exact**, and argued as such: each key module builds its Hessian from its own cached input, and the whole block's inputs were captured in one forward before any module was quantized |

Smoothing and low-rank pick their axis per search rather than taking it from the config:
`calib/smooth_parallel.py::choose_smooth_parallel_axis` and
`quant/lowrank_parallel.py::choose_low_rank_parallel_axis`. The reasoning is in those modules' header
comments and is worth reading before touching either: the candidate axis has a serial floor (the
reference outputs are recomputed in full on every rank), and the group axis has a different one (the
largest group is one rank's serial work however many ranks there are). `DEEPCOMPRESSOR_SMOOTH_PARALLEL_AXIS`
and `DEEPCOMPRESSOR_LOWRANK_PARALLEL_AXIS` force an axis, for getting back to previous behaviour
without editing a recipe.

Nothing here claims bitwise identity with a single-GPU run in general. The one place the code states
a numerical cost outright is offloading: `nn/residency.py` records that a streamed run is not
bit-identical to a resident run and cannot be, because moving a block reallocates it and cuBLAS may
sum in a different order -- with a measured effect on one smoothing group in twenty-two.

## 8. Runtime state versus persisted state

Smoothing, the block Hadamard rotation and low-rank branches each have two halves, and only one of
them reaches the state dict.

| Stage | Persisted half | Runtime half |
| --- | --- | --- |
| smoothing | `W * s` folded into the weights | the `x / s` side: an `ActivationSmoother` forward hook, or `out_smooth_cache_key` on the absorber, plus `in_smooth_cache_key` on every member |
| block rotation | `W M` folded into the weights | the `x M` side: a `BlockHadamardHook` pre-hook owning a `BlockHadamard` module (buffers, so residency moves it), rebuilt from `rotate.pt` |
| low-rank | the weight with the branch residual already subtracted | the branch itself, registered as a forward hook and never a child module |

The branch is not a child module on purpose: making it one would add keys to `state_dict` and break
both checkpoint loading and the Nunchaku export.

So loading a saved model is not "apply the stages again". The explicit appliers are
`smooth.py::apply_diffusion_smooth_runtime`, `rotate.py::apply_diffusion_rotation_runtime` and
`lowrank.py::apply_diffusion_branch_runtime`; all three install runtime state and touch no weights.
**Rebuild = load the weight state dict + the three appliers, in any order.**
`load_diffusion_weights_state_dict` does exactly that, and `ptq()` follows the same rule at the top:
with a `model.pt` being loaded, the smoothing and rotation stages call their runtime appliers rather
than folding. The three input hooks do have a meaningful firing order -- smoothing scale, then
rotation, then branch: the scale is per channel and was searched in the unrotated basis, and the
branch's `L1` was fitted on the rotated input -- but the order is settled by
`calib/rotate.py::settle_input_hook_order`, which every installer calls, not by the order the
appliers are called in. The previous arrangement re-ran the full application and relied on a later
`load_state_dict` to overwrite the re-folded weights -- ordering magic that produced pure noise when
violated, and the reason the appliers exist.

Two guards protect the reverse mistake: `_check_fuse_setting` refuses a smooth cache written under a
different `proj.fuse_when_possible`, and `_assert_branches_are_covered` refuses a branch cache that
does not cover every branch the model wants -- a stale cache otherwise fails several frames away with
`eval_inputs should not be None`.

## 9. The plugin boundary

`app/diffusion/models/base.py` holds the contract; `model_plugin_registry` holds the instances. A
plugin decides four things and nothing else:

- **What model this is** -- `names` / `matches_name`, `build_pipeline`, `extract_model`,
  `build_device`, `post_build`, `check_requirements`.
- **What its blocks look like** -- the frozen layout dataclasses `DiTModelStructLayout`,
  `TransformerBlockStructLayout`, `AttentionStructLayout`, `FeedForwardStructLayout`,
  `ExtraModuleLayout`, plus `struct_factory` for a topology no layout can express.
- **How it is run and cached** -- `ActivationCacheLayout`, `BlockReplayLayout`, `DenoiserCallLayout`,
  `prepare_calib_inputs`, `trim_calib_sample`, `cache_identity`.
- **How it is exported** -- `export_spec` / `export_specs`.

The registry is lazy (`load_builtins`, `import_plugin`): importing it must not require model weights,
and optional third-party imports stay inside plugin methods. Lookup goes both ways -- by pipeline name
(`get`, `maybe_get`) and by object type (`find_model`, `find_pipeline`, `find_block`, `find_owner`),
which is how the struct layer asks "who owns this module" without naming anyone.
`bind_struct_factories` registers the plugins' declared types with `DiffusionModelStruct._factories`.

Writing a plugin is `docs/adding_a_new_model.md`; this section is not a substitute for it.

## 10. Extension points, and things not to touch

Extend here:

- **A new model** -- a plugin under `app/diffusion/models/`. See `docs/adding_a_new_model.md`.
- **A new layer rule** -- the ordered table in `quant/layers.py`, or `quant.layers` overrides in a
  model YAML, which are read after it and win. There is no second place to list a layer.
- **A new export target** -- a `ModelExportSpec` under `backend/nunchaku/specs/` assigned to a
  plugin's `export_spec`. The converter asks the plugins; it keeps no list.
- **A new calibration pass** -- a module under `quant/` that walks `iter_layer_activations` with its
  own `cache_prefix`, a `StageArtifact` for its cache file, and a `StageCheckpoint` for resume. If it
  mutates weights, add its prefix to `_WEIGHT_STORE_STAGES`.

Leave alone unless you have read the reasoning and mean to change it:

- **The commit-after-every-layer rule** in `store_setup.py::_commit_layer`. Making it conditional
  reintroduces a restore that resolves to a version older than memory.
- **The manifest-after-file order** in `stage_checkpoint.py::record`, and the fingerprint guard.
- **`prepare_denoiser`'s ordering.** It is one function rather than a documented sequence because each
  step changes which modules exist, and the caches are keyed on the configuration rather than the
  model.
- **Model names in shared code.** `nn/struct.py`, `nn/patch.py` and the calibration passes are
  test-enforced to be model-agnostic. The hook belongs in `models/base.py`.
- **Making a low-rank branch a child module.** It would change `state_dict` keys and break both
  checkpoint loading and the export.
- **`sharding.py`.** It is a re-export shim; add nothing to it.
