## Why

Adding a DiT model currently duplicates PTQ entrypoints, calibration collectors, structural key maps,
patch functions, skip lists, and export branches. Distributed execution also needs shared cache and
collective safety rules rather than model-local orchestration.

## What Changes

- Add a lazy diffusion model plugin registry for loading and genuine input differences.
- Add distributed PTQ safety and algorithm-independent task sharding.
- Probe runtime tensor graphs and apply auditable, fingerprinted transform specs.
- Resolve layer quantization through ordered role/name/class overrides.
- Derive structural evidence from model declarations and runtime execution.
- Describe backend output naming with model export specs.

## Capabilities

### New Capabilities

- `diffusion-model-plugins`: DiT models use one PTQ path and a thin registered plugin.
- `diffusion-graph-transforms`: Runtime graph evidence replaces model-specific linear patch families.
- `diffusion-layer-recipes`: Format, recipe, and preset are orthogonal selectors.
- `diffusion-structure-evidence`: Declared blocks and runtime evidence can audit hand-written structs.

### Modified Capabilities

- `lowrank-svd-task-parallel`: Shared distributed safety and task execution now own rank orchestration.

## Impact

The change affects diffusion PTQ, calibration collection, model structure discovery, configuration,
and Nunchaku export. UNet behavior and `app/llm` remain compatible.
