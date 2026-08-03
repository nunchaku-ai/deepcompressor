## 1. Foundation

- [x] Add distributed PTQ context, atomic caches, safe gathers, and generic task sharding.
- [x] Add runtime graph probe, transform specs, fingerprint validation, and equivalence checks.
- [x] Add model plugin registry and migrate standard DiT pipeline loading.

## 2. Configuration and structure

- [x] Add ordered layer rules and compact format/recipe/preset selectors.
- [x] Preserve legacy skip and cache identities for the SVD+GPTQ selector path.
- [x] Add report-only structure evidence derivation and comparison CLI.
- [ ] Run structure reports on Flux.1, QwenImage, Flux2 Klein, and Boogu calibration samples.

## 3. Export and model migrations

- [x] Add export spec types and Flux output policies.
- [x] Add QwenImage, Flux2 Klein, Boogu, and Z-Image plugin modules.
- [ ] Run real-model graph and numerical A/B gates for Flux.1, QwenImage, Flux2 Klein, and Boogu.
- [x] Delete legacy SGFR and model-specific collectors after equivalent plugin collectors exist.

## 4. Distributed validation

- [x] Add CPU/Gloo multi-process consistency tests and collective lint checks.
- [ ] Record single-GPU versus four-GPU Boogu and Klein scale/branch tolerances, peak memory, and time.
