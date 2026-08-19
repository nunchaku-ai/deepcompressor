## Why

SeedVR2 low-rank PTQ spends significant time in per-module SVD decomposition. Data-parallel calibration and naive per-layer parallelism both risk incorrect calibration semantics, because low-rank error evaluation depends on the layer inputs produced by the current sequential model state.

## What Changes

- Add an experimental low-rank SVD task-parallel path for diffusion PTQ.
- Preserve sequential layer input propagation before dispatching SVD/error work.
- Dispatch independent low-rank SVD tasks within a layer/state window across available ranks or devices.
- Merge per-task branch state dictionaries back into the existing `branch.pt` format.
- Keep existing single-process low-rank calibration as the default fallback.

## Capabilities

### New Capabilities
- `lowrank-svd-task-parallel`: Diffusion PTQ can parallelize low-rank SVD tasks without violating layer input dependencies.

### Modified Capabilities

## Impact

- Affects diffusion low-rank weight calibration internals and SeedVR2 PTQ configuration/entrypoint.
- Requires PyTorch distributed launch only when task parallelism is enabled.
- Does not change saved branch cache format.
