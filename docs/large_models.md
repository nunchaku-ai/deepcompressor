# Quantizing a Model Larger Than the GPU

Upstream DeepCompressor runs in one process on one GPU and expects the denoiser to be resident.
Neither limit is inherent to post-training quantization: the calibration passes visit one block at
a time, replay it on what the block before it produced, and quantize it from its own cached input,
so the parameters that have to be anywhere expensive at any moment are one block's. This fork
exploits that. The running example is a 60 GB bf16 denoiser and four 46 GB cards.

## 1. Which knob for which symptom

Set them in this order; each row assumes the rows above it.

| Symptom | Knob | Default |
| --- | --- | --- |
| The model does not fit on one GPU | `quant.calib.offload_layers: true` | `false` |
| Host RAM blows up once you run several ranks | `quant.calib.weight_store_checkpoint` + `weight_store_scratch` | `""` |
| Host RAM is a multiple of what one rank should need | `quant.calib.num_workers: 0` | `8` |
| Calibration takes a day | `quant.calib.sample_sharding` and the three search axes | all `false` |
| The spill lands on slow or small disk | `DEEPCOMPRESSOR_FILE_CACHE_ROOT` | `.tmp` under the working directory |
| The run died at block 37 of 46 | `resume: <dir>` (top level) | `""` |
| A cache-warm rerun does not reproduce the cold run | `quant.calib.apply_on_device` | `true` |

All of these are read from the same config a single-GPU run uses, and none of them changes a cache
path.

## 2. Block streaming: `quant.calib.offload_layers`

With `offload_layers` set, the pipeline is built on the host — `_build_device` returns CPU when
offloading, because putting the blocks on the device first would defeat the point and would not
fit. Everything that is *not* a block (embeddings, output head, a token refiner's trailing norm)
is moved to the device once, because every pass needs it and it is small. The blocks stay on the
host and travel one at a time.

Two motions, both in `deepcompressor/nn/residency.py`. The per-layer passes **hold**:
`ModuleResidency.held` brings a block in and keeps it there for the whole visit, so a pass that
runs the block over every cached batch pays one transfer. The passes that run the whole model —
the graph transform, the calibration forward — **stream**: `ModuleResidency.streaming` brings each
block in on its forward pre-hook and sends it back on its forward hook, so only the block
currently executing is resident. Both use `move_module` rather than `Module.to`, because a
low-rank branch is attached by `as_hook().register(module)` and is never a child module, so a
plain `.to` would leave it behind.

**What it requires.** Something must name the blocks while the model is still on the host, earlier
than the calibration struct exists. `declared_transformer_blocks` asks the plugin's
`dit_model_layout()` first, falls back to building the struct for its `block_structs`, and finally
to the diffusers convention (`transformer_blocks` / `single_transformer_blocks` `ModuleList`s). If
nothing answers, the run stops with `quant.calib.offload_layers is set but no plugin describes the
blocks of <model>`.

**What it costs.** One host-to-device transfer per block per pass, plus the copy back on release
and a `torch.cuda.empty_cache()`. The residency docstring records the measurement: Klein-9B
truncated to 5.6B parameters, against a device budget capped at 8.56 GiB, runs out of memory
without offloading at a peak of 8.41 GiB and completes with it at a peak of 5.60 GiB. It is not
bit-identical to a resident run and cannot be — moving a block allocates it afresh, its alignment
differs, cuBLAS may pick a different algorithm. The cached activations come out identical; in the
measured comparison the smoothing search picked the same candidate in twenty-one groups out of
twenty-two, and in the twenty-second two near-tied candidates swapped.

Generation inherits the budget: evaluation calls `enable_sequential_cpu_offload` and pins the
hook-owned low-rank branches to the device, since Accelerate only manages registered submodules.

## 3. The weight store on disk

Streaming fixes the device, not the host. The safetensors loader copies every tensor into private
anonymous memory, so four ranks make four identical 60-something-GiB copies before the first pass
runs. The store fixes that.

```yaml
quant:
  calib:
    offload_layers: true                                  # required
    weight_store_checkpoint: /models/<model>/transformer   # the .safetensors shards
    weight_store_scratch: /mnt/nvme/ws-scratch             # fast local disk
```

Point `weight_store_checkpoint` at the directory that actually holds the denoiser's
`*.safetensors` shards — for a diffusers layout that is the `transformer/` subdirectory, not the
repository root. Point `weight_store_scratch` at fast local disk with room for the stages. A
checkpoint without a scratch directory raises `quant.calib.weight_store_checkpoint is set but
weight_store_scratch is not`; a checkpoint directory with no shards in it raises too.

**It requires `offload_layers`, and does not fail without it.** Parameters already on the device
are not views and a restore would skip them, so the store logs a warning ending in `is set but
offload_layers is not; ignoring the store` and the run continues without one. Check for that line
before concluding the store is on.

**The model.** `attach` replaces each host-resident parameter with a memory-mapped view of its
tensor in the checkpoint (`UntypedStorage.from_file(path, shared=False)`, i.e. `MAP_PRIVATE`).
Reads share the page cache across every rank mapping the same shard and the kernel can reclaim
them; writes privatize one page in one process and never touch the file. The loader's anonymous
copies are freed by the swap. Attach verifies each view against the loaded parameter and refuses a
mismatch — the guard against a checkpoint that is not the one the loader loaded; a parameter whose
name, dtype or shape does not match is left resident and counted in the log line, not an error.

Around each visit, `materialize` clones the block's views into private memory before a pass that
rewrites them; afterwards `_commit_layer` releases the block from the device, has the main process
`writeback` the block to the current stage's overlay, barriers, refreshes every rank's index, and
`restore`s the block to views of the file just written. The write goes to
`<layer>.safetensors.tmp` and is renamed into place, so a reader never sees a torn shard. A rank's
private weight memory is therefore one block, not one model.

**The overlay stack.** The original checkpoint at the bottom, one scratch directory per stage
above it in the order the stages run, and a tensor resolves to the topmost file that has it. From
`_WEIGHT_STORE_STAGES`, the stages are `smooth` → `lowrank` → `wgts-range` → `gptq`; the
activation pass iterates layers too, but its prefix (`acts`) is not a store stage and writes no
overlay. Nothing is ever written to the original checkpoint, so any prefix of the pipeline can be
re-run by deleting scratch directories. The stage subdirectories are cleared at the start of every
run; nothing else under the scratch directory is touched.

**Sizing the scratch.** `writeback` saves *every* parameter of the visited layer, in the layer's
dtype, mutated or not. One stage therefore costs the total parameter size of the visited blocks —
essentially the model — and the run costs that times the number of stages that actually run. For a
60 GB bf16 denoiser with all four enabled, budget on the order of 240 GB plus headroom. A recipe
with no smoothing and no low-rank writes two overlays rather than four. One exception to all of
it: `quant.calib.replay_quantized` makes the GPTQ pass replay each layer *after* visiting it, and
a replayed mutation cannot be committed, so that pass warns and runs without the store.

## 4. Four GPUs

Two different things get parallelized, and they are independent.

**The forward pass.** `quant.calib.sample_sharding` (default `false`) splits the calibration
samples across ranks for all four calibration stages: smoothing, low-rank branches, weight range
search, and activation ranges. Rank *r* takes `range(r, len(dataset), world_size)`, runs the
forward on its slice, spills the block's activations to a file shard, `all_gather_object`s the
shard metadata, and maps every rank's shard back with `torch.load(..., mmap=True)`. The search
still sees the full sample set while host memory stays near one copy. Per-layer shard directories
are deleted as the loop advances, the whole cache directory at the end. The flag is inert unless
the process group is really initialized, so the same file works under `python` and `torchrun`.

**The search.** Three further axes, each a plain boolean, each `false` by default:

| Flag | What it splits |
| --- | --- |
| `quant.smooth.task_parallel` | the smoothing candidate population (propagated to `smooth.proj` and `smooth.attn`) |
| `quant.wgts.low_rank.task_parallel` | the independent SVD branch tasks |
| `quant.wgts.kernel_gptq.task_parallel` | the key modules of a block, one per rank |

The GPTQ axis is exact rather than approximate: a block's key modules are independent under GPTQ
because each builds its Hessian from its own cached input, and the whole block's inputs were
captured in one forward before any module was quantized. Every rank ends up holding all of the new
weights. Section 5 of `docs/adding_a_new_model.md` gives the same account from the plugin side.

```bash
export DEEPCOMPRESSOR_FILE_CACHE_ROOT=/mnt/nvme/dc-file-cache

torchrun --nproc_per_node=4 -m deepcompressor.app.diffusion.ptq \
  examples/diffusion/configs/model/<model>.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  examples/diffusion/configs/svdquant/gptq.yaml \
  configs/large-run.yaml \
  --save-model ./out-nvfp4/
```

**The constraint.** Sharding requires every calibration sample to reach a block with identical
auxiliary forward arguments. The layer kwargs are taken from each rank's first local sample and
fingerprinted (tensors by shape, dtype and a SHA-256 of their bytes; unhashable objects by type
name), and the fingerprints are compared across ranks at every layer. A dataset that mixes
resolutions or sequence lengths fails explicitly rather than letting ranks drift apart:

```
Layer <name> received different forward keyword arguments on different ranks (...).
Sample sharding requires every calibration sample to share them;
disable quant.calib.sample_sharding for this dataset.
```

The dataset itself is fingerprinted across ranks before the loop starts. **None of these flags
changes a cache path**, so a run can move between one and four GPUs in either direction and reuse
the stage caches it already computed.

## 5. Where the spill goes

`make_file_cache_dir` resolves, in order: the per-stage variable, then
`DEEPCOMPRESSOR_FILE_CACHE_ROOT`, then `.tmp` relative to the working directory. The main process
creates a `mkdtemp` under it and broadcasts the path.

| Variable | Holds |
| --- | --- |
| `DEEPCOMPRESSOR_FILE_CACHE_ROOT` | the fallback root for everything below |
| `DEEPCOMPRESSOR_SMOOTH_FILE_CACHE_DIR` | sharded activations, smoothing pass |
| `DEEPCOMPRESSOR_LOWRANK_FILE_CACHE_DIR` | sharded activations, low-rank pass, and the branch cache |
| `DEEPCOMPRESSOR_WGTS-RANGE_FILE_CACHE_DIR` | sharded activations, weight-range pass |
| `DEEPCOMPRESSOR_GPTQ_FILE_CACHE_DIR` / `..._ACTS_...` | sharded activations, GPTQ and activation-range passes |
| `DEEPCOMPRESSOR_ORIG_WEIGHTS_FILE_CACHE_DIR` | the original-weight spill |

The per-stage names are built as `DEEPCOMPRESSOR_{cache_prefix.upper()}_FILE_CACHE_DIR`, and the
weight-range prefix is `wgts-range`, so that one variable contains a hyphen and most shells will
not `export` it. Set it with `env 'DEEPCOMPRESSOR_WGTS-RANGE_FILE_CACHE_DIR=...' torchrun ...`, or
just use the root variable it falls back to. Whatever you point these at must hold one block's
activations for the whole world at once, and the search reads them back repeatedly through an
mmap. Network storage will dominate the run time; use local NVMe.

## 6. The dataloader trap

**`quant.calib.num_workers` must be `0` for any run that mutates weights.** The default is `8`.

`iter_samples` builds a `torch.utils.data.DataLoader` with `num_workers=self.config.num_workers`,
and on Linux those workers are forked. A forked worker shares the rank's weight heap
copy-on-write. A stage that mutates weights — smoothing dividing scales out, GPTQ replacing them —
privatizes those pages, and privatizes them in every worker that inherited them. The bill is not
one model per rank but one model per worker per rank: eight workers on four ranks is thirty-two
copies of a 60 GB model. Nothing is lost by setting it to zero — `DiffusionCalibDataset` loads
every sample into memory in its constructor, so there is no I/O latency left for a worker to hide.

## 7. Resuming a run that died

`resume: ./run-checkpoints` is a top-level field (CLI `--resume`), empty by default, which
disables the mechanism. Set, it holds one subdirectory per pass: `smooth`, `lowrank`,
`wgts-range`, `gptq`.

**Recorded per block:** a `<block-name>.pt` holding what that block produced — smoothing scales,
branch tensors, quantizer settings, or for GPTQ the quantized weights themselves — plus a
`manifest.json` holding the fingerprint and the completed block names in the order they finished.
The block file is written under a `.pending` name and renamed, and *only then* is the manifest
rewritten: a crash between the two leaves an orphan file the next run recomputes, which is
wasteful and correct, where the other order would leave a manifest promising a file that is not
there. Only the main process writes. The manifest is keyed by module name and records no rank, so
a checkpoint written by a four-rank run is readable by a two-rank run.

**The fingerprint guard** is `"|".join(config.generate_dirnames())` — the same key the
configuration already computes for its stage caches, so the two cannot drift apart. A manifest
written under a different configuration is refused: `the checkpoint in <dir> was written for a
different configuration (...). Resuming would mix results from two quantizations.`

**What a resumed run still redoes:** the calibration forward, for every pass whose later blocks
depend on earlier ones. Smoothing, low-rank and GPTQ all visit every block again, and a completed
block's record is loaded and *reapplied* — the scale divided out, the branch attached, the
quantized weights copied back — because the blocks after it are calibrated on what it produces.
The weight-range pass is the exception: it changes nothing in the model, so a completed block is
skipped outright.

**What it skips:** the searches themselves, which is where the time goes. And when a checkpoint
covers *every* layer a pass would visit — checked by name, not by count — the pass skips collecting
activations altogether rather than paying a full forward to reach a loop that does nothing. The
GPTQ checkpoint costs about the size of the model on disk, because it keeps produced weights
rather than settings that could be recomputed; that is the intended trade.

## 8. Determinism: `quant.calib.apply_on_device`

Default `true`. The apply loops — the ones that replay a cached stage instead of searching —
historically ran wherever the blocks lived, which under offloading is the host, while the search
loops hold each block on the device. bf16 arithmetic is not device-invariant, so the same cached
scales applied on a different device give ulp-different weights, and GPTQ amplifies that into a
deterministic cold/warm divergence. With `apply_on_device` set, an apply loop holds each block on
the device exactly as the search loop does, and a cache-warm run converges bitwise to the
cache-cold run that wrote the cache.

Set it `false` only to reproduce the older behaviour when comparing against artifacts produced
before it existed. It has no effect without `offload_layers`, since both branches are then no-ops.

## 9. A worked example

`configs/large-run.yaml` — an overlay on a model config and a recipe, holding only the large-model
decisions:

```yaml
resume: /mnt/nvme/h3-run/checkpoints     # per-block resume for all four passes

quant:
  calib:
    data: h3-t2v
    path: datasets/{dtype}/{model}/{protocol}/{data}/s64
    num_samples: 64
    batch_size: 1
    num_workers: 0                       # NOT the default (8); see section 6
    offload_layers: true                 # blocks live on the host, one visits the device
    apply_on_device: true                # default; warm run reproduces the cold run bitwise
    weight_store_checkpoint: /models/minimax-h3/transformer   # the .safetensors shards
    weight_store_scratch: /mnt/nvme/h3-run/ws-scratch         # ~4x model size, local NVMe
    sample_sharding: true                # 64 samples split 16/16/16/16 across the ranks
  smooth:
    task_parallel: true                  # split the smoothing candidate population
  wgts:
    low_rank:
      task_parallel: true                # split the SVD branch tasks
    kernel_gptq:
      task_parallel: true                # one key module per rank; exact, not approximate
```

Launched with the model config, the format, the recipe and this overlay, in that order:

```bash
# One block's activations for the whole world land here, and the search mmaps them back.
export DEEPCOMPRESSOR_FILE_CACHE_ROOT=/mnt/nvme/h3-run/file-cache

torchrun --nproc_per_node=4 -m deepcompressor.app.diffusion.ptq \
  configs/model/minimax-h3.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  examples/diffusion/configs/svdquant/gptq.yaml \
  configs/large-run.yaml \
  --save-model /mnt/nvme/h3-run/nvfp4/
```

The `minimax-h3*` plugin is in tree; a model config for it is not, so write that one yourself.
`examples/diffusion/configs/model/flux2-klein-9b.yaml` and
`examples/diffusion/configs/model/boogu-image-edit-turbo.yaml` are the two checked-in configs that
already turn on `sample_sharding` and the search axes; neither needs the weight store, so the
store block above has no in-tree precedent to copy.

Three log lines to check before walking away: `- Weight store: N parameters rebased to
memory-mapped views (M left resident), scratch at ...` (absent, or preceded by the `ignoring the
store` warning, means the store is off), `- Sharding 64 calibration samples over 4 ranks, spilling
activations to ...`, and `* Resumable: keeping finished blocks under ...`. If the run then dies at
block 37, restart the identical command; the fingerprint check refuses it if the configuration
moved.
