## Context

The implementation is layered so model plugins cannot become a new location for copied quantization
logic. The shared layers are distributed safety, graph evidence, structure evidence, ordered layer
selection, and export policy.

## Decisions

1. Plugins own loading, device staging, text encoders, and calibration input conventions only.
2. Graph transformations are serialized and fingerprint validated before application.
3. Existing skips remain the downstream representation while ordered rules generate them.
4. Structural evidence is report-only until it matches current structs on every supported model.
5. Shared caches are rank-zero published atomically and all gathered tensor objects are CPU copies.
6. Backend compatibility key names are per-model output policies.

## Validation

Unit tests cover registry behavior, graph equivalence, distributed object safety, rule ordering,
selector matrices, structure evidence, and export key policies. GPU model A/B and four-rank numerical
checks remain required before deleting all legacy entrypoints.
