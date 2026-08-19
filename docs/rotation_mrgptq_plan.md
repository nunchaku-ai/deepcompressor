# MR-GPTQ: micro-rotated GPTQ for the NVFP4 path

A plan, not a change. Nothing described here exists in the repo yet. It extends
`docs/rotation_integration.md`, which audits the *existing* global-Hadamard stage and lists what is
broken about turning it on; the stage proposed here is a different mechanism, and every one of that
audit's findings is answered below rather than inherited. Read that document first.

Reference implementation: FP-Quant (IST-DASLab, arXiv 2509.23202), read at the commit cloned on
2026-08-18. Line numbers below refer to that checkout; the paper's own numbers are not repeated here
because they are LLM perplexities on Llama/Qwen and say nothing about a UNet.

Immediate driver: on SD 1.5 (DreamShaper 7, `runs/ds7/nvfp4-model`) the worst modules under NVFP4
are the GEGLU feed-forward down projections. `tools/diffusion/probe_fakequant.py` reports a median
per-module error of 6.4% and a worst case of 17.9% on `up_blocks.3...ff.net.2`, and on that module
the input side carries the error (about 18%) while the weight side is at about 9.8%. Smoothing has
already flattened the outliers; what remains is 4-bit resolution on a heavy-tailed input, which is
what a rotation applied *at the quantization boundary* is for.

---
> **Status (2026-08-19): phases 0 and 2 have landed.** The stage exists as `quant.wgts.rotation`
> (`examples/diffusion/configs/svdquant/rotate-g64.yaml`, `rotate-g32.yaml`), the algebra and
> plumbing are gated by `tests/test_micro_rotation.py`, and a DreamShaper 7 INT4 A/B is recorded
> in §7 below. Four decisions differ from the text of §3 and are the ones to read first:
>
> 1. **A stage of its own, not a `prepare_layer_fn` inside the layer visit.** The fold needs no
>    activations, and putting it inside the first weight pass would have left the *warm* paths
>    unrotated -- a cached `branch.pt` is replayed onto the weight through
>    `calibrate_diffusion_block_low_rank_branch` without any visit -- so the branch would have been
>    subtracted from `W` while it was fitted on `W M`. `ptq()` now runs
>    `rotate_diffusion_weights` between smoothing and the original-weight snapshot, under
>    `build_apply_residency`, and everything after it reads the rotated basis. The weight-store
>    commit of the next iterating pass writes the folded weight, exactly as it does for the folded
>    smoothing scale.
> 2. **No ordered rebuild contract.** §3(b) proposed "rotation applier last"; that is wrong for the
>    branch, whose pre-hook must read the *rotated* input. Instead
>    `calib/rotate.py::settle_input_hook_order` puts smoothing scale, rotation, branch in that order
>    on the module's pre-hook registry, and every installer -- the smoothing runtime applier included
>    -- calls it. The contract stays *load the weights + the three appliers, in any order*, and
>    `tests/test_micro_rotation.py::InputHookOrderTest` runs all six installation orders.
> 3. **Fingerprint through the cache path, not `generate_dirnames`.** The rotation component
>    (`w.rot.g64/w.rot.include.[fdp]`) is inserted after `smooth` in `generate_cache_dirpath`, so
>    `smooth.pt` stays shared and `branch.pt`, `wgts.pt`, `acts.pt` move; the resume fingerprint in
>    `build_stage_checkpoints` appends the same component.
> 4. **Includes are roles.** `includes: [ffn_down_proj]` expands through the default key map to
>    `down_/mid_/up_ffn_down_proj` on a UNet, as the extra-weight includes do; a plan that ends up
>    naming no module is an error, not an empty `rotate.pt`. (The first DS7 run wrote an empty
>    record and quantized everything unrotated in perfect silence, which is the audit's finding §3
>    all over again; the guard came out of that.)
>
> Also: `ptq()` refuses a `model.pt` whose `rotate.pt` presence disagrees with the configuration,
> `load_diffusion_weights_state_dict` takes the records, the probe describes the hook as
> `input rotation` and keeps it running under the reference forward, and the export side (§4) is
> untouched -- still fake-quant only.

> **Status (2026-08-18): phase 1 was run ahead of phases 0 and 2, as a standalone measurement
> on captured activations -- see `docs/rotation_demo.md`. Its verdict reshapes this plan:
> rotation makes NVFP4 slightly worse in every configuration and on both models tried, and
> helps INT4 g64 (block G=64) and MXFP4 (block G=32) substantially. The FP-Quant paper's own
> tables say the same. What follows is therefore scoped to **INT4 and MXFP4**; the NVFP4
> arms are kept only as the negative control. Sections 1-4 are unchanged in mechanism; the
> target formats, phase 1 and the effort table below are revised.**


## 1. What MR-GPTQ does that the existing stage does not

The existing stage (`calib/rotate.py:98-117`, driven by `app/diffusion/quant/rotate.py`) folds one
full-width Hadamard `H_n` (`n = in_features`) into a target's weight, `W <- W H_n`, installs a
`HadamardTransformHook` that computes `x H_n` at runtime, and does this **once, before smoothing,
outside any calibration loop** (`ptq.py:167-173`). GPTQ later quantizes whatever weight it finds.

MR-GPTQ differs in three ways, all visible in FP-Quant's code:

1. **The rotation is block-diagonal, of size G.** `HadamardTransform` (`src/transforms/transforms.py:74-87`)
   is `hadamard_transform(x.view(-1, group_size), scale=1/sqrt(group_size))`: the last axis is cut
   into blocks of `G` and each block is rotated by the same `H_G`. As a matrix, `R = I_{n/G} (x) H_G`.
   `G` is `--hadamard_group_size`, default 128 (`model_quant.py:247-251`); the inference library
   defaults to 32 and admits `{16, 32, 64, 128}` for NVFP4 (`inference_lib/.../utils/config.py:23,37-40`).
   G is aligned to the kernel's online rotation, not to the 16-wide NVFP4 scale block.

2. **The rotation is applied to the weight before the scales are searched and before the
   error-compensation loop runs, and the Hessian is built from rotated activations.** In
   `src/quantization/gptq.py`:
   - one transform per input group, built once per block (`:292-295`): `qkv_in`, `o_in`,
     `gate_up_in`, `down_in`;
   - the block's forward rotates the activation *and* the weight it is multiplied by, so the
     Hessian hook sees the rotated input: `x = self.down_in_transform(x); down = self.down_proj(x,
     self.down_in_transform)` (`src/utils/llama_utils.py:69-70`), `QLinear.forward` applies
     `in_transform(weight, inv_t=True)` (`src/quantization/qlinear.py:35-37`), and the hook records
     `inp[0]` (`gptq.py:360-364`) -- which is already `R x`;
   - the weight is rotated before the two-level scale is computed: `weight =
     layer_transform(layer.weight, inv_t=True)` then `quantizer.get_quantization_params(weight)`
     (`gptq.py:354-358`), and again for all seven projections before `quantize()` (`gptq.py:394-401`);
   - `step()` (`gptq.py:126-197`) then runs the ordinary column loop on that rotated `self.W`
     with per-group scales indexed by column group (`:176,180`) and the usual error feedback
     (`:183-187`).

3. **There is no smoothing anywhere in FP-Quant** (`grep -ri smooth src model_quant.py` is empty).
   The rotation is the only activation treatment. That matters for §3(d).

Why the rotation has to be inside the loop for NVFP4, and not folded before or after it. NVFP4
quantizes a group of 16 with an FP8 e4m3 block scale derived from that group's amax, under an FP32
global scale (`src/quantization/quantizer.py:107-115,143-160`; ours: `sfp4_e2m1_all` with
`group_shapes [[-1,-1],[1,16,...]]` and `scale_dtypes [null, sfp8_e4m3_nan]`,
`examples/diffusion/configs/svdquant/nvfp4.yaml`). The group scale is a function of the *rotated*
group. `Q(W R^T)` and `Q(W) R^T` are different tensors -- the second is not on the FP4 grid at all --
so the rotation cannot be applied after quantization; and if it is applied before but the error
feedback still uses the unrotated Hessian, the compensation minimises the wrong quadratic. Everything
GPTQ reads -- the tensor, the scales, the Hessian, the column order -- has to be in the same basis, and
FP-Quant puts all of it in the rotated one.

Why a global rotation buys little for NVFP4 and buys something for INT4 g64/g128. With a per-channel
or per-64/128 INT4 scale, one outlier channel sets the step size for a wide group, and spreading its
energy over `n` channels with `H_n` shrinks that group's range at everyone's expense -- the QuaRot
argument, and the case the existing stage covers. With a per-16 FP8 block scale the outlier already
costs only its own 16 elements; a full-width Hadamard then raises every block's amax by roughly
`|o|/sqrt(n)` while lowering one, and for `n >> 16` the sum is close to a wash. What a block-scaled
FP4 format still pays for is the *within-block* crest factor and the mismatch between the E2M1 grid
and a heavy-tailed distribution; a rotation over `G` in `[16, 128]` attacks exactly that, at
`O(G)` online cost per element instead of `O(n)`, and without coupling every column of the row into
one dense transform. This is the argument, not a measurement; phase 1 measures it.

---

## 2. Mapping FP-Quant onto this repository

Algebra, for a linear `y = W x` with `W: [out, in]`, `in = m * G`, `R = I_m (x) H_G`, `H_G` symmetric
orthogonal (`H_G = H_G^T = H_G^{-1}`):

```
stored weight     W' = W R^T = W (I (x) H_G)          (rotate each G-block of columns by H_G)
runtime input     x' = R x                            (rotate each G-block of x by H_G)
identity          W' x' = W R^T R x = W x
Hessian           H' = sum x' x'^T = R (sum x x^T) R^T = R H R^T
GPTQ              minimise ||(W' - Q(W')) H'^{1/2}||  in the rotated basis; nothing else changes
```

`H_G` is the Sylvester matrix for power-of-two `G` and `lhs (x) rhs` otherwise -- both already
produced by `HadamardMatrix.get(G, scale=True)` (`utils/math/hadamard.py:65-97`), and applied by
`hardmard_transform` (`:48-62`), which is exactly FP-Quant's `view(-1, G) @ H_G` once it is handed
`G` instead of `n`.

| FP-Quant piece | Here: reused | Here: new |
| --- | --- | --- |
| `HadamardTransform(group_size)` (`transforms.py:74-87`) | `HadamardMatrix.get(G)`, `hardmard_transform` with `n := G`; the Kronecker branch for non-power-of-2 `G` | a `BlockHadamardHook` = `HadamardTransformHook` (`calib/rotate.py:42-63`) parameterised by `G`, applying `x.view(-1, G)`; the tensors held as buffers of a small `nn.Module` so `iter_hook_owned_modules` (`nn/residency.py:50-72`) moves them (audit §2) |
| weight fold `layer_transform(weight, inv_t=True)` (`gptq.py:354,395-401`) | `hadamard_in_channels`'s fold half (`calib/rotate.py:109-112`) with `view(-1, G)` | split into `fold_block_hadamard(module, G)` and `hook_block_hadamard(module, G)` -- two functions, because the rebuild needs the second alone (audit §7) |
| Hessian on rotated inputs (`gptq.py:360-364`) | `gptq_quantize` step 2 (`quantizer/kernel/gptq.py:237-247`) unchanged, *provided the cached inputs are already `R x`* -- see §3(a) | fallback if a cache is ever captured pre-rotation: rotate `x` at `gptq.py:239` (`x = (x.view(-1, G) @ H_G).view_as(x)`) before the outer product. Prefer not to need it |
| two-level scale on rotated weight (`gptq.py:356`, `quantizer.py:143-160`) | `Quantizer._quantize` step scales (`quantizer/impl/base.py:229-251`) and the range search in `calibrate_dynamic_range` (`quant/weight.py:113-119`) -- both read `module.weight`, so both are in the rotated basis once the weight is folded before they run | nothing |
| act-order, damping, block loop (`gptq.py:146-187`) | `gptq.py:261-349` unchanged; the permutation acts on rotated columns and on `R H R^T` consistently | nothing |
| export dict with `forward_hadamard_matrix` (`gptq.py:425-444`) | -- | per-module rotation record, §3(b) |

Where it lands in `quantizer/kernel/gptq.py`: nowhere, if the plan in §3(a) holds -- the kernel
receives `tensor = W'` from `module.weight.data` (`quant/weight.py:152-153`) and `inputs` that were
cached after the rotation hook fired, and computes `R H R^T` at lines 237-247 without knowing it.
The phase-0 test asserts this equality directly.

What is genuinely new, in one list: the per-`G` fold + hook pair; a per-block "prepare" step inside
the layer visit that applies it before the block's activations are captured; the rotation record and
its runtime applier; the fingerprint entry; the export field.

---

## 3. Integration with this fork's machinery -- audit findings, one by one

**(a) A layer-visit stage, not a whole-model pass.** `rotate_diffusion` walks every `nn.Linear`,
converts the model to `float32` in one go, and skips residency, the weight-store commit and the
resume record (audit §1, §2). The micro rotation instead happens *inside the visit of the first
weight pass that touches the block*. Concretely: `_iter_layer_activations`
(`dataset/cache.py:363-380`) holds the layer (`with residency.held(layer)`, `:368`) and then
registers the `CacheHook`s (`:371-380`) before running the block's forward. A `prepare_layer_fn(layer_name,
layer)` argument, threaded through `iter_layer_activations` in `quant/layer_visit.py:79-214`, is
called at `:369` -- after the hold, before the cache hooks. The weight passes (`lowrank`,
`wgts-range`, `gptq`, all in `quant/weight.py`) pass a function that, for every target module of the
block not yet rotated, folds `W <- W R^T` in float64 on the held device and registers the hook. Consequences:

- pre-hooks fire in registration order (`utils/hooks/hook.py:135`), the cache hook is registered
  after the rotation hook, so every cache the pass captures -- the GPTQ inputs, the range-calibration
  inputs, the branch inputs -- holds `R x`. That is what makes §2's "kernel unchanged" true.
- the fold happens on the held layer, so it is a per-block `float64` round trip and not a model-wide
  `float32` copy (audit §2, item 6);
- `_commit_layer` (`quant/store_setup.py:96-126`) runs after the yield, so the rotated weight is
  written to that pass's overlay and restored as a file-backed view; no `rotate` overlay is needed
  (audit §1);
- modules the block loop never visits are never rotated, which is the correct default -- the stage
  only rotates what it will quantize.

The first pass to visit a block is `lowrank` when the branch is enabled (`weight.py:468-...`), else
`wgts-range`. Rotating before the branch means the branch is fitted to `W'` and its `L1` consumes
`R x` (its `AccumBranchHook` is registered after the rotation hook). That keeps one input path for
the kernel; see §4.

Idempotence is by record, not by inspection: a module is rotated iff the run's rotation record has an
entry for it (below). A second visit -- the next pass, or a resumed run that restored the block from
a `gptq` checkpoint (`weight.py:639-670`) -- installs the hook half only. This is the audit §3 hazard
(double application is a silent no-op) closed by construction.

**(b) The rebuild half.** New `apply_diffusion_rotation_runtime(model, config, rotation_state_dict)`
in `app/diffusion/quant/rotate.py`, the mirror of `apply_diffusion_smooth_runtime`
(`quant/smooth.py:233-256`): walks the structs, installs `BlockHadamardHook` per record, touches no
weight. Record shape, one entry per rotated module, saved as `rotate.pt` beside `smooth.pt` /
`branch.pt` through `store.artifact("rotation records", "rotate")`:

```
rotation_state_dict[module_name] = {
    "group_size": 128,                    # int; R = I (x) H_G
    "signs": None | int8[G],              # explicit sign vector for a randomised H_G; never a seed
    "kind": "hadamard",                   # reserved; "identity" allowed for ablation
}
```

No matrix is stored: a plain `H_G` is regenerated bit-identically (`HadamardMatrix.get` is
`scipy.linalg.hadamard` plus a fixed table; audit §3 hashed it across processes). A random sign flip
`H_G diag(s)` is `G` bytes; storing the vector rather than the RNG seed is what removes the
global-RNG dependence the audit found at `calib/rotate.py:120-133`. FP-Quant itself stores the
`G x G` matrix per module (`gptq.py:427-444`, `inference_lib/.../linear.py:175-186`); that is 32 KB
at `G=128` and is the export format's business (§4), not the checkpoint's.

The contract sentence in `quant/lowrank.py:187-190`, `quant/smooth.py:124-131` and
`docs/architecture.md` §8 changes from "load the weight state dict + both appliers, in any order" to:
*load the weight state dict + smooth applier + branch applier in any order, then the rotation
applier last.* Ordering re-enters because the rotation is a pre-hook whose position among the other
pre-hooks is meaningful (§3(d)); `apply_diffusion_rotation_runtime` asserts that no `ActivationSmoother`
or `AccumBranchHook` is registered on a target after it, and raises rather than installing.
`load_diffusion_weights_state_dict` (`weight.py:739`) gains a `rotation_state_dict` argument and
calls it; `_restore_block_weights` calls it for the one block; `ptq.py:232-241` passes it; the
probe (`app/diffusion/probe.py`, driven by `tools/diffusion/probe_fakequant.py`) rebuilds through
`ptq()` and inherits it. `backend/nunchaku/engine.py:523` is §4.

**(c) Fingerprint.** Two places, both additive so existing cache paths do not move:

- `DiffusionModuleQuantizerConfig.generate_dirnames` (`quant/quantizer/config.py:361-388`) appends
  `mr.g{G}.[{sorted keys}]` to the *weight* name when the micro rotation is enabled. That name is what
  `build_stage_checkpoints` fingerprints (`stage_io.py:135`), so a `--resume` directory written
  without the rotation is refused (audit §5, for this stage; the general hole for smoothing stays open
  and is out of scope here).
- `generate_cache_dirpath` (`quant/config.py:193-232`) inserts the same component *after*
  `smooth_dirpath` is built and before `branch_dirpath`. Smoothing runs before the rotation exists
  and searches in the unrotated basis, so `smooth.pt` is unaffected and stays shared; `branch.pt`,
  `wgts.pt`, `acts.pt` and `model.pt` all depend on it and move.

**(d) Smoothing.** A per-channel scale does not commute with a block rotation: `H_G diag(s) !=
diag(s) H_G` unless `s` is constant on each block. So the two cannot be reordered after the fact,
and the order has to be fixed once. Decision: **smooth first, in the unrotated channel basis; rotate
second, at the quantization boundary.** The stored weight is `(W diag(s)) R^T`; the input path is
`R diag(1/s) x`. Reasons:

- the smoothing search (`smooth_diffusion_task`, `quant/smooth.py:133-189`) is per input channel and
  its whole premise is that channels have individual magnitudes; after a Hadamard they do not;
- with this order, absorption is untouched. An absorbed scale is a producer-side edit *upstream* of
  the module's pre-hooks (`_absorbers`, `smooth.py:66-77`; `scale_absorbers`, `nn/struct.py:360-398,
  712-722`): the producer emits `x/s`, the rotation hook applies `R`, the module computes
  `(W diag(s) R^T)(R x/s) = W x`. The collision the audit measured in §6 is specific to the existing
  stage, which registers its hook *before* smoothing (`ptq.py:170` precedes `smooth.py:187`) so the
  scale is searched in the rotated basis and can no longer be divided out of an unrotated producer.
  Here the rotation hook is registered during the weight passes, after `smooth.py:187/228`.
- FP-Quant has no smoothing (§1, item 3), so it does not answer the question; the closest thing it
  does is fuse the FP4 global scale across a fused group (`gptq.py:366-383`), which is unrelated.

The residual, honest caveat: the smoothing scale was optimised for quantization error *without* the
rotation, so it is not the scale one would pick with it. Phase 1 therefore runs an ablation arm --
rotation with `smooth.proj` disabled for the target keys -- before anyone tunes the search.

**(e) Targets, first.** `ffn_down_proj` first, on every family: `DiffusionFeedForwardStruct.scale_absorbers`
returns `[]` for it everywhere (`nn/struct.py:712-716`, an activation sits between the projections),
so its smoothing is always hook-only, it is the module the probe names, and its input is where the
error is. Second, `attn_add_*` inputs (the cross-attention key/value stream, `nn/struct.py:380-383`,
also hook-only) -- but note that the SD recipes committed in `f3468c6` put `role:attn_add` at bf16
because Nunchaku's SDXL engine keeps it in full precision, so on SD 1.5 that key is not quantized at
all and the second target only exists on the DiT families. Absorbed groups (`qkv_proj`, `up_proj` on
`sd-unet`, `o_proj` through `v_proj`) are excluded from the target set until phase 1's ablation says
whether smoothing should stay on under a rotation at all; the order in (d) makes them *correct*, the
question is whether they are *useful*.

Two more interactions worth writing down:

- `collect_activation_orig_weights` (`ptq.py:213-224`) snapshots weights before the weight passes.
  It runs only when `needs_acts_quantizer_cache` (`quant/config.py:168`) -- static activation ranges
  -- which the NVFP4 recipe does not use (`ipts.static: false`). A recipe that does would replay
  unrotated weights against rotated inputs; the stage must refuse that combination until the snapshot
  is taken post-rotation.
- The activation quantizer hook (`quant/activation.py`) is registered after the weight passes and so
  after the rotation hook: it quantizes `R x` per 16, which is the FP-Quant kernel's order.

---

## 4. Deployment: what "done" means

Nunchaku's format has no rotation slot -- zero hits for `hadamard` or `rotation` in that repository.
Its `SVDQW4A4Linear` computes `Q_w Q_x + L2 L1 x` on a smoothed input, and every operand it knows how
to load is one of: packed 4-bit weight, scales, smoothing vector, `L1`, `L2`. A checkpoint produced by
this stage carries `W' = (W diag(s)) R^T` and needs `R` applied to `x` before both the GEMM and the
`L1` down-projection (§3(a)); loaded as-is it computes `W R^T x`, a different function, silently --
the same failure `docs/rotation_integration.md` §7 records for the existing global stage on the
INT4-g64 path. **Neither rotation can be deployed to Nunchaku today.** Until §4 lands somewhere, the
output of this stage is a fake-quant checkpoint for measurement, and the recipes must say so.

Minimum export-side change, for whoever owns the kernel:

- a per-module `hadamard_group_size` field (int, `0` = none) next to the smoothing vector in the
  exported module; optionally the `G x G` matrix as FP-Quant does (`forward_hadamard_matrix`,
  `inference_lib/.../linear.py:175-186`);
- the online rotation in the fused GEMM prologue, before the per-16 amax/FP8-scale step. The reference
  is `inference_lib/src/fp_quant/module/triton/nvfp4.py:19-106`: load `H_G` (`:28-31`), reshape the tile
  to `(BLOCK/G, G)` and `tl.dot` it (`:41-42`), regroup to 16 (`:45`), take the block amax and FP8
  scale (`:52-55`), quantize. One extra small matmul per tile; `G` divides the tile width.
- `L1` exported in the rotated basis (it was fitted there), so the prologue rotates once and both
  branches read the rotated tile.

The INT4-g64 path with the existing global stage has the same gap and a worse one: `G = n`, so the
prologue would be a full-width transform per token, and the store carries `W H_n` with nothing to
say so.

---

## 5. Phases and gates

**Phase 0 -- algebra and plumbing, CPU only.** New `tests/test_micro_rotation.py`.

- `fold_block_hadamard` + `hook_block_hadamard` on a random `nn.Linear` with `in = m*G`, float64:
  `W' (R x) == W x` to `1e-12` for power-of-two `G` and for a Kronecker `G` (e.g. `G = 12 * 8`, which
  exercises `HadamardMatrix.get_lhs`); and the block-reshape path equals a dense `torch.kron(I, H_G)`
  reference on the same inputs.
- rebuild bit-exactness: rotate live, save `state_dict` + record, rebuild from both with
  `apply_diffusion_rotation_runtime` alone, assert bit-identical outputs on the same input. This is
  the property the audit's §7 found missing.
- Hessian: cache inputs through the hook, build `gptq.py:237-247`'s Hessian, assert `== R H R^T`.
- degeneracy: with `G = in_features` the new path equals the existing `hadamard_in_channels`
  followed by today's `gptq_quantize`; with rotation disabled the new code path is bit-identical to
  today's GPTQ output on the same weight and cache. Both must hold or the change touched something
  it should not have.
- `apply_diffusion_rotation_runtime` raises when an `ActivationSmoother` is registered after it.

Gate: all green under `/opt/conda/envs/deepcompressor2/bin/python -m pytest`, no GPU. Effort: two to
three days. Risk: low; the failure mode is a wrong reshape, which the dense reference catches.

**Phase 1 -- fake-quant, done ahead of time; see `docs/rotation_demo.md`.** The question phase 1
was to answer -- does a block rotation reduce the error on the gated down-projection input, and at
which `G` -- was measured directly on captured tensors from DreamShaper 7 (GEGLU, 1280 wide) and
FLUX.2 Klein (SwiGLU, 9216 wide), under RTN, under a minimal GPTQ, and under this repository's full
weight path (range search + rank-32 branch + GPTQ + scale sweep), all with the rotation in the
basis the plan specifies. Result, output error with everything on:

| format | no rotation | best block rotation |
| --- | --- | --- |
| NVFP4 | **10.98%** | 11.39% (global), 11.46% (G=128) -- worse in every arm |
| INT4 g64 | 18.80% | **12.79% (G=64)** |
| MXFP4 g32 (activation RTN) | 14.45% | **11.27% (G=32)** |

The identity control and a bit-exact cross-check against `DiffusionActivationQuantizer` were run.
So the gate as originally written -- a material drop on `ff.net.2` under NVFP4 -- is **not met, and
will not be**: the FP-Quant paper's Lemma 2 and its Table 1 say why (at G=16 with an e4m3 block
scale, the native heavy tail quantizes better than the rotated Gaussian). The MR-GPTQ claim for
NVFP4 rests on the combination with an MSE scale search and act-order, which this repository's
scale sweep and range calibration already cover -- and those, not the rotation, are what moved
the error here (14.41% -> 10.98%).

Phase 1 is therefore closed with the following decisions, which the later phases inherit:

- **Target formats: INT4 (G=64) and MXFP4 (G=32).** `quant.wgts.rotation` is refused with a clear
  error when the weight or activation format is NVFP4, rather than silently accepted and useless.
- **MXFP4 exists now** as `examples/diffusion/configs/svdquant/mxfp4.yaml` -- a pure configuration,
  because the dtype system's exponent path (`uexp8_all`, `simple_quantize`'s `is_exponent` branch)
  already rounds a block scale to a power of two; `format: mxfp4` is accepted by the config. It is
  the format that benefits from this stage the most after INT4, and the one with no backend.
- **Rotation before the branch stays** (§3(a)); the INT4 numbers show the two compose (23.34% ->
  16.30% from rotation alone, 12.79% with the branch on top).
- **Smoothing under rotation** is left on for phase 2 as §3(d) argues, with one added note: on both
  tensors smoothing moved NVFP4's activation error by under 0.1 points and INT4's by under 1, so
  the ablation phase 2 owes is "is smoothing worth its hook on a gated down-projection at all",
  under every format, not only under rotation.

**Phase 2 -- rebuild contract, fingerprint, tests.** `rotate.pt` artifact; `apply_diffusion_rotation_runtime`
wired into `load_diffusion_weights_state_dict`, `_restore_block_weights`, `ptq()`, the probe;
`generate_dirnames` and `generate_cache_dirpath` entries; `docs/architecture.md` §8 table row and the
contract sentence in three places; a resume test that kills a run mid-`gptq` and resumes it with the
rotation on, asserting the finished blocks are restored *with* their hooks. Gate: `tests/` green,
cold/warm convergence on the DS7 run (the `apply_on_device` criterion this fork already holds
itself to). Effort: three to four days. Risk: medium; the ordered-applier contract is a real change to
a rule two modules state today, and it must be stated where they state it.

**Phase 3 -- export and kernel.** Out of scope for this repository. Blocked on Nunchaku growing the
field and the prologue in §4. Until then the stage ships as fake-quant only and the exporter refuses
a checkpoint whose `rotate.pt` is non-empty rather than emitting a wrong one.

---

## 6. Effort, risk, and what not to do

| Phase | Effort | Main risk |
| --- | --- | --- |
| 0 | 2-3 days | none beyond a wrong reshape; caught by the dense reference |
| 1 | done (`docs/rotation_demo.md`) | closed: NVFP4 negative, INT4/MXFP4 positive |
| 2 | 3-4 days | the ordered rebuild contract; a hook installed in the wrong position is a silent wrong function |
| 3 | not ours | Nunchaku format and kernel |

Do not:

- build or enable a rotation for NVFP4. Measured on two models and stated in the FP-Quant paper:
  it costs accuracy under RTN and buys nothing under GPTQ + branch + sweep. The stage refuses it;
- turn on the existing `quant.rotation.transforms` stage for an NVFP4 run. It is the mechanism §1
  argues is near-useless for a per-16 scaled format, it sits outside every contract this fork added
  (`docs/rotation_integration.md`, all seven findings), and it would register its hook before
  smoothing, which is the ordering §3(d) rejects;
- store a dense `n x n` matrix anywhere -- not in `model.pt`, not in `rotate.pt`, not in the export.
  `G` and an optional sign vector regenerate `R`; FP-Quant's `G x G` buffer is the outer bound;
- rotate a module whose smoothing is absorbed until phase 1's ablation has said whether smoothing
  belongs under a rotation at all. The order in §3(d) makes it correct; nothing yet says it is useful,
  and those are the modules where a wrong answer to the ordering question costs the most;
- rotate through `rotate_diffusion` or any other whole-model walk. The prepare step in the layer visit
  is the only entry point, so that residency, commit and resume see it;
- infer the record from the config at rebuild time. The record is what was done; the config is what
  was asked. They differ on the modules the visit never reached.

---

## 7. First run through the real stage: DreamShaper 7, INT4 g64, 2026-08-19

Configs `runs/ds7/int4-s128-nk.yaml` (A) and `runs/ds7/int4-s128-rot64.yaml` (B), both on the
Nunchaku-aligned recipe with `__default__ + int4 + gptq` and 128 calibration samples; B adds
`svdquant/rotate-g64.yaml`. Both loaded the same `smooth.pt` from the shared cache (the rotation
component sits after it in the path). Measured by `tools/diffusion/probe_fakequant.py` on
calibration sample 0, each checkpoint rebuilt from disk through `ptq(load_dirpath=...)` -- so the
numbers for B come through `rotate.pt`, `apply_diffusion_rotation_runtime` and the settled hook
order (`activation smoother -> input rotation -> low-rank branch -> input quantizer`, as the probe
lists them).

The 16 rotated modules (`*.ff.net.2`, GEGLU down projection, 1280 -> 320/640/1280), relative
error against the smoothed-and-rotated reference:

| | weight | input | output |
| --- | --- | --- | --- |
| A, no rotation (median over 16) | 11.39% | 17.70% | 14.17% |
| B, block Hadamard G=64 (median over 16) | 10.14% | **9.71%** | **8.05%** |
| worst module, A -> B (`up_blocks.3.attentions.0...ff.net.2`) | 9.58 -> 8.85% | 16.36 -> 10.15% | 18.13 -> 12.13% |

Every one of the 16 improved on all three columns; the input error roughly halves, which is what
the standalone demo (`docs/rotation_demo.md`, 18.8% -> 12.8% on one tensor with everything on)
predicted. Model-wide: median output error over the 128 quantized modules 7.71% -> 7.47%; worst
module 18.13% -> 13.27%; the 112 non-target modules moved by -0.006 points on average, i.e. not
at all beyond the different replayed inputs they see downstream.

Cold/warm convergence (the `apply_on_device` criterion): a second run with every cache present --
`rotate.pt`, `branch.pt` replayed through the warm apply path, GPTQ cold -- produced `model.pt`
and `scale.pt` bit-identical to the cold run, 0 of 766 weights and 0 of 256 scales differing, on
a different GPU of the same node.

Not measured yet: images (both checkpoints exist under `runs/ds7/`), MXFP4 g32 through the stage,
and the smoothing-under-rotation ablation §5 owes.

