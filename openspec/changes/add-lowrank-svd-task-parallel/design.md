## Context

Low-rank calibration currently runs inside `calibrate_diffusion_block_low_rank_branch()`. For each eligible module or grouped module set, `QuantLowRankCalibrator` builds a `LowRankBranch` from the quantized weight residual and evaluates error using the current layer cache. The heavy operation is `torch.svd_lowrank()` in `LowRankBranch.reset_parameters()`.

The layer cache is not arbitrary: `iter_layer_activations()` advances blocks sequentially using previous layer outputs. That means cross-layer parallel calibration can use stale inputs unless it first materializes the correct inputs for each task under the current model state.

## Goals / Non-Goals

**Goals:**
- Parallelize low-rank SVD work across tasks that share a valid layer input state.
- Preserve the existing branch state dict format and normal load path.
- Keep single-process behavior unchanged when task parallelism is disabled.
- Avoid sample-shard DP for this feature.

**Non-Goals:**
- Do not parallelize unrelated layers using stale full-precision caches.
- Do not redesign GPTQ or smooth search in this change.
- Do not require tensor/model parallel execution of a single SVD.

## Decisions

- Build explicit low-rank calibration tasks from the existing grouping rules in `calibrate_diffusion_block_low_rank_branch()`.
  - This avoids changing grouped qkv/shared branch behavior.
- Process layers sequentially, but distribute eligible tasks within the current layer when their inputs/eval cache are valid.
  - This respects the existing previous-layer-output dependency.
- Each worker evaluates full calibration data for its assigned tasks.
  - This avoids sample reduce logic and matches the user's target bottleneck: SVD and task-level error evaluation.
- Write per-rank temporary branch shards and merge them on rank 0.
  - The merged artifact remains compatible with existing `branch.pt` loading.

## Risks / Trade-offs

- Some layers may have too few low-rank tasks to occupy all GPUs -> fallback naturally leaves ranks idle.
- Each rank may still hold a model replica in the first implementation -> task parallelism improves time more than memory.
- SVD numerical results may vary slightly across devices -> compare tolerances in tests rather than exact bit equality.
