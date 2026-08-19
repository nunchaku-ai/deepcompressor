# The block Hadamard rotation stage

`quant.wgts.rotation` rotates the input channels of chosen modules at the quantization boundary:
after smoothing, before the low-rank branch, the range search and GPTQ. Every `G`-wide block of a
target's input channels is multiplied by the same `G × G` Hadamard `M`; the weight is folded once
(`W ← W M`) and a pre-hook rotates the input at runtime (`x ← x M`), so the module still computes
`W xᵀ` while everything the quantizer sees -- weight, cached inputs, Hessian -- is in a basis where
a heavy-tailed input has been spread into something closer to Gaussian, which is what a uniform
4-bit grid wants. It is a stage of its own in `ptq()`, produces `rotate.pt`, and is rebuilt from
that file exactly. It helps INT4 and MXFP4 and is refused for NVFP4.

This is the user guide. The measurement that motivated it is `docs/rotation_demo.md`; the design
and the audit it answers are `docs/rotation_mrgptq_plan.md` (status block at the top, §3, §7);
where it sits in `ptq()` is `docs/architecture.md` §2 step 5 and §8. How its effect is measured is
`docs/probe_fakequant.md`. It is not the model-wide `quant.rotation` stage (`rotate_diffusion`,
one full-width Hadamard per hidden dimension, folded before smoothing); see §7.

## 1. What it does

Row-vector convention throughout, as `calib/rotate.py` states it: an input row `x` becomes `x M`
and a weight `W` of shape `[out, in]` becomes `W M`, so `(W M)(x M)ᵀ = W Mᵀ M xᵀ = W xᵀ`. `M` is
the scaled Sylvester Hadamard for a power-of-two `G` (the Kronecker construction the repository
already uses otherwise) and, with `random: true`, `diag(signs) H` -- the channels are sign-flipped
before they are mixed. Applied to every `G`-wide block of the input axis it is the block-diagonal
`R = I_{n/G} ⊗ M`; nothing ever materialises `R`.

Smoothing comes first and is untouched. The smoothing scale `s` is per input channel and was
searched in the unrotated basis, where channels have individual magnitudes; after a Hadamard they
do not. So the stored weight is `(W diag(s)) M`, the runtime input is `(x / s) M` -- smoother hook,
then rotation hook -- and the arithmetic is `(W diag(s) M)((x/s) M)ᵀ = W xᵀ`. The activation cache a
weight pass captures for a rotated module holds `(x/s) M`, so the Hessian GPTQ builds from it is
`Mᵀ H M`, the branch's `L1` is fitted on the rotated input, and the range search sees the rotated
weight. `tests/test_micro_rotation.py::BlockHadamardAlgebraTest` checks the identity to `1e-12` in
float64 for a power-of-two `G`, a Kronecker `G`, random signs, and that the Hessian is the rotated
Hessian; `test_full_width_group_matches_existing_hadamard_path` checks `G = in_features` against
the existing full-width path.

## 2. When to use it

Measured on real activations before anything was built (`docs/rotation_demo.md`, the DreamShaper 7
GEGLU down-projection input after smoothing; INT4 and NVFP4 rows are output error through the full
weight path with GPTQ, branch and scale sweep, the MXFP4 row is activation-side RTN error):

| format | no rotation | block rotation | verdict |
| --- | --- | --- | --- |
| INT4 g64 | 18.80% | 12.79% (G=64) | use it |
| MXFP4 | 14.45% | 11.27% (G=32) | use it, one rotation per e8m0 block |
| NVFP4 | 10.98% | 11.39-11.46% (any G) | refused |

The mechanism is the format's scale. NVFP4's per-16 e4m3 scale represents a block's outlier almost
exactly and the other fifteen values are near zero anyway; rotation spreads the outlier into sixteen
mid-sized values that land where e2m1 is coarsest, and the error goes up. INT4's uniform grid
wastes its levels on the tail and gains from being handed a Gaussian; MXFP4's power-of-two scale
can be off by 2× and the rotation buys back what the scale loses. `DiffusionQuantConfig._check_rotation`
therefore raises for `format: nvfp4` and for any weight or activation quantizer that
`_looks_like_nvfp4` (a 4-bit float element under an e4m3 block scale, whatever the recipe calls it);
`tests/test_micro_rotation.py::ConfigTest` pins all three answers.

**Targets.** The shipped recipes rotate `ffn_down_proj` only: the GEGLU (SD UNet) or SwiGLU (DiT)
down projection. Its input is the product of two distributions and heavy-tailed by construction --
kurtosis 25.9 on DreamShaper, 88.6 on FLUX.2 Klein -- it is the module the probe names worst under
every 4-bit format tried, and its smoothing is hook-only everywhere (`scale_absorbers` returns `[]`
for it: an activation sits between the projections, so there is no producer to fold `1/s` into).
That last fact matters for the ordering argument above: with a hook the smoother is a pre-hook on
the same module and `settle_input_hook_order` (§5) can put it before the rotation.

Two rules the planner enforces rather than documents:

- **A shared-input group is rotated whole or not at all.** `plan_diffusion_weight_rotation` walks
  `unite_shared_inputs(iter_projection_groups(layer))` and raises when only some member keys of a
  group are included. The weight passes capture one activation cache per group, from one member's
  hook; a member left unrotated would be calibrated on a rotated input it never receives.
- **An enabled rotation that names nothing is an error**, not an empty `rotate.pt`. The first DS7
  run wrote an empty record and quantized everything unrotated in perfect silence, which is exactly
  the failure the stage exists to rule out.

**Not yet:** groups whose smoothing is *absorbed* into a producer (`qkv_proj`, `up_proj` on the SD
UNet, `o_proj` through `v_proj`). The order smoother → rotation makes them correct -- an absorbed
scale is a producer-side edit upstream of the module's pre-hooks, so the module still receives
`x/s` and the hook rotates that -- but the smoothing scale was optimised for quantization error
*without* the rotation, and the ablation that would say whether smoothing belongs under a rotation
at all (`docs/rotation_mrgptq_plan.md` §5, phase 1) has not been run. Rotate `ffn_down_proj` until
it has.

## 3. Turning it on

The configuration is `DiffusionWeightRotationConfig`, an optional field of the weight quantizer, so
it follows the `enable_<field>` convention of the other optional stages:

```yaml
quant:
  wgts:
    enable_rotation: true
    rotation:
      group_size: 64        # G; every target's in_features must be a multiple. Default 64
      includes:             # roles or concrete keys; a partial shared-input group is refused
      - ffn_down_proj
      random: false         # sign-flip each block's channels before mixing (QuIP). Default off
      seed: 0               # the seed the per-module sign vectors are drawn from when random
```

`includes` are **roles**. `ffn_down_proj` expands through the model's key map to every concrete
key that spells it -- `down_ffn_down_proj`, `mid_ffn_down_proj`, `up_ffn_down_proj` on the SD UNet,
`ffn_down_proj` on a DiT -- exactly as the extra-weight includes do, so one recipe names the same
modules on every model. A name that is neither a role nor a key of any supported model is a
`KeyError` at config time. A key is a target when it is included *and* quantized on at least one
side (`_rotates`); an included key at the bf16 tier is left alone.

Two overlays ship, and both say in their header what they measured and that they are fake-quant
only:

| file | G | for |
| --- | --- | --- |
| `examples/diffusion/configs/svdquant/rotate-g64.yaml` | 64 | INT4 g64: one rotation per INT4 scale group |
| `examples/diffusion/configs/svdquant/rotate-g32.yaml` | 32 | MXFP4: one rotation per e8m0 scale block |

Add one to a run's config stack. The DS7 INT4 A/B, arm B (`runs/ds7/int4-s128-rot64.yaml` sets
`save_model: runs/ds7/int4-s128-rot64-model`, 128 calibration samples, `skip_gen`/`skip_eval`):

```bash
python -m deepcompressor.app.diffusion.ptq \
    examples/diffusion/configs/model/sd1.5-dreamshaper-7.yaml \
    examples/diffusion/configs/svdquant/__default__.yaml \
    examples/diffusion/configs/svdquant/int4.yaml \
    examples/diffusion/configs/svdquant/gptq.yaml \
    examples/diffusion/configs/svdquant/rotate-g64.yaml \
    runs/ds7/int4-s128-rot64.yaml
```

Arm A is the same line without `rotate-g64.yaml` and with `runs/ds7/int4-s128-nk.yaml`. Under
`torchrun` the stage behaves like the others: records are planned once (they depend on the
configuration and the model structure, not on data or rank), stored by the main process, and the
fold runs on every rank's replica.

## 4. What it produces

**`rotate.pt`** -- one record per rotated module, keyed by module name:

```python
{"kind": "hadamard", "group_size": 64, "signs": None}          # random: false
{"kind": "hadamard", "group_size": 64, "signs": int8[64]}      # random: true
```

The record is what was *done*, not what was asked. No matrix is stored -- `G` and the sign vector
regenerate `M` bit for bit through `block_hadamard_matrix` -- and the signs are kept as a vector
rather than a seed so that nothing at rebuild time depends on an RNG (`_draw_signs` derives them
from `seed` and the module name, once, at planning). A record naming a module the model does not
have is a `RuntimeError` at install; a record whose width disagrees with a hook already on the
module is too.

**Cache path.** `generate_cache_dirpath` inserts the rotation's components right after the
smoothing ones, as `w.rot.g64/w.rot.include.[fdp]` (`w.rot.g64.rnd0` with random signs; the
include list goes through the same abbreviation the skip lists do). So on the DS7 run:

```
runs/diffusion/cache/quant/qdiff.128/smooth/.../smooth.proj.skip.[tan+tn]/sd1.5-dreamshaper-7.pt
runs/diffusion/cache/quant/qdiff.128/rotate/.../smooth.proj.skip.[tan+tn]/w.rot.g64/w.rot.include.[fdp]/sd1.5-dreamshaper-7.pt
runs/diffusion/cache/quant/qdiff.128/branch/.../w.rot.g64/w.rot.include.[fdp]/lowrank.../sd1.5-dreamshaper-7.pt
```

`smooth.pt` sits *before* the component and is shared between the rotated and unrotated runs (the
scales are searched in the unrotated basis and do not depend on the rotation, and both DS7 arms
loaded the same file); `rotate.pt`, `branch.pt`, `wgts.pt` and `acts.pt` sit after it and move.
`tests/test_micro_rotation.py::ConfigTest::test_int4_accepts_rotation_and_moves_every_cache_after_smooth`
pins that. The run's save directory gets `rotate.pt` through the same `StageArtifact` protocol as
the other stage files (`docs/architecture.md` §3): a symlink to the cache when it was loaded or
stored there, a copy otherwise.

**Resume.** `build_stage_checkpoints` in `stage_io.py` appends the same `w.rot.*` components to
the resume fingerprint, so a `resume:` directory of blocks finished without the rotation is refused
with it, and vice versa. The stage itself has no per-block checkpoint; it needs none, the fold is
seconds.

**`model.pt`** holds `W M` (after smoothing, `(W diag(s)) M`) for every rotated module and the
plain weight for every other. It is a different function without its hooks, which is why the
loader below insists on the records.

## 5. Runtime and rebuild

The runtime half is a `BlockHadamardHook` pre-hook owning a `BlockHadamard` module whose `matrix`
is a non-persistent float32 buffer -- a module rather than a bare tensor so that residency, which
finds hook-owned modules and moves them with their block, moves it (`test_hook_moves_with_residency`).
The multiply runs in float32 (or the input's precision, if higher) and is cast back to the input's
dtype, which is what a fused kernel doing the rotation in its prologue would produce.

Pre-hooks fire in registration order, and on a rotated module the order carries meaning:

```
activation smoother  ->  input rotation  ->  low-rank branch  ->  input quantizer
   x / s                   (x/s) M            L1 reads (x/s) M      quantizes (x/s) M
```

The scale is per channel and was searched in the unrotated basis, so it has to divide the input
before the rotation mixes the channels; the branch's `L1` was fitted on the rotated input, so it has
to read after. `calib/rotate.py::settle_input_hook_order` imposes that order on the module's
pre-hook registry (smoother rank 0, rotation rank 1, everything else 2, using the same `move_to_end`
that `register_forward_pre_hook(prepend=True)` uses), and **every installer of one of the two
ordered hooks calls it** -- the smoothing pass and its runtime applier in `quant/smooth.py`, and
`_install` in `quant/rotate.py`. The branch needs no call: whatever is installed after a settle
lands at rank 2, and whatever is installed before it is moved. That is what keeps the rebuild
contract of `docs/architecture.md` §8 intact:

> Rebuild = load the weight state dict + `apply_diffusion_smooth_runtime` +
> `apply_diffusion_rotation_runtime` + `apply_diffusion_branch_runtime`, in any order.

`InputHookOrderTest::test_every_installation_order_computes_the_same` runs all six orders.

The two halves of the stage are two functions over the same records:

| | called from | does |
| --- | --- | --- |
| `rotate_diffusion_weights` | `ptq()` on a quantization run, and on a probe rebuild before the original-weight snapshot | `fold_block_hadamard` (`W ← W M`, float64, in place, per block under `build_apply_residency`) + `hook_block_hadamard` + `settle_input_hook_order` |
| `apply_diffusion_rotation_runtime` | `ptq()` when a `model.pt` is being loaded; `load_diffusion_weights_state_dict` | hook + settle only; the saved weight already holds `W M` |

Both go through `_install`, which is idempotent by inspection: a module already carrying a block
Hadamard hook of the recorded width is left alone, weight and hook, so a second application in the
same process -- a resumed pass, a probe rebuilding through `ptq()` -- is a no-op rather than a
second fold. `test_rotate_then_rebuild_is_bit_exact` folds, saves, rebuilds through the runtime
applier and checks the outputs match bitwise.

Two guards on the load path:

- `ptq()` refuses a `model.pt` whose `rotate.pt` presence disagrees with `quant.wgts.rotation`
  (`FileNotFoundError`: "the checkpoint and the configuration disagree about the block rotation").
  A rotated checkpoint without its hooks computes `W M xᵀ`; an unrotated one with hooks computes
  `W (x M)ᵀ`; both are silently wrong, so neither loads.
- `load_diffusion_weights_state_dict` raises when the rotation is enabled and no
  `rotation_state_dict` was given.

The probe (`docs/probe_fakequant.md`) describes the hook as `input rotation` with detail
`block Hadamard G=64`, marks it non-quantizing, and keeps it running under the reference forward
along with the smoother -- the reference weight is `(W diag(s)) M`, so the reference input has to be
`(x/s) M` for the comparison to be the module against itself. Its hook list on a rotated DS7 module
reads `activation smoother`, `input rotation`, `low-rank branch`, `input quantizer`, in that order,
which is the settled order made visible.

## 6. Results

DreamShaper 7 (SD 1.5), W4A4 INT4 g64 SVDQuant+GPTQ, 128 calibration samples, Nunchaku-aligned
recipe; A = `runs/ds7/int4-s128-nk-model` (no rotation), B = `runs/ds7/int4-s128-rot64-model`
(`rotate-g64.yaml`, `ffn_down_proj`); both loaded the same `smooth.pt`. Measured with the probe on
calibration sample 0, each checkpoint rebuilt from disk -- so B's numbers came through `rotate.pt`,
`apply_diffusion_rotation_runtime` and the settled hook order. The 16 rotated `*.ff.net.2` modules
(1280 in-features, 20 blocks of 64):

| | weight err | input err | output err |
| --- | --- | --- | --- |
| A median over 16 | 11.39% | 17.70% | 14.17% |
| B median over 16 | 10.14% | 9.71% | 8.05% |
| worst module `up_blocks.3.attentions.0.transformer_blocks.0.ff.net.2`, A → B | 9.58 → 8.85% | 16.36 → 10.15% | 18.13 → 12.13% |

All 16 improved on all three columns; the input error roughly halves, which is what the standalone
demo predicted. Model-wide: median output error over the 128 quantized modules 7.71% → 7.47%; worst
module 18.13% → 13.27%; the 112 non-target modules moved −0.006 points on average -- not at all
beyond the different replayed inputs they see downstream.

**Warm ≡ cold.** A second run of B with every cache present -- `rotate.pt` loaded, `branch.pt`
replayed through the warm apply path, GPTQ cold -- produced `model.pt` and `scale.pt` bit-identical
to the cold run: 0 of 766 weights and 0 of 256 scales differ, on a different GPU of the same node.
That is the `apply_on_device` criterion (`docs/architecture.md` §4) holding through the new stage,
and the reason the stage is its own step rather than a `prepare_layer_fn` inside the first weight
pass: a cached branch is replayed onto the weight without any layer visit, and a fold inside the
visit would have left that path unrotated.

Pages: `reports/ds7-int4-nk-probe.html`, `reports/ds7-int4-rot64-probe.html`, and the merged
`reports/ds7-int4-ab-probe.html` (each with its `.measurements.json`). `docs/probe_fakequant.md`
§5 walks through reading them.

## 7. Limits

- **Fake quantization only.** Nunchaku's format has no rotation slot: `SVDQW4A4Linear` loads a
  packed 4-bit weight, scales, a smoothing vector, `L1` and `L2`, and nothing else. A checkpoint
  from this stage carries `(W diag(s)) M` and needs `M` applied to `x` before both the GEMM and the
  `L1` down-projection; loaded as-is it computes a different function, silently. What the export
  would need (`docs/rotation_mrgptq_plan.md` §4): a per-module `hadamard_group_size` next to the
  smoothing vector, the online rotation in the fused GEMM prologue before the per-block amax/scale
  step (one small matmul per tile; FP-Quant's Triton kernel is the reference), and `L1` exported
  in the rotated basis. Until then, a rotated checkpoint is for measurement, and the recipes say so.
- **Not measured yet:** generated images from either DS7 arm (both checkpoints exist under
  `runs/ds7/`); MXFP4 through the stage (`rotate-g32.yaml` is configured and config-tested, not
  run); the smoothing-under-rotation ablation, which is what gates rotating absorbed groups (§2).
- **The other rotation stage is a different mechanism.** `quant.rotation` / `rotate_diffusion` folds
  one full-width Hadamard per hidden dimension *before* smoothing, persists nothing, and has the
  integration problems catalogued in `docs/rotation_integration.md`. Do not enable it for INT4,
  MXFP4 or NVFP4 runs alongside or instead of this stage: block beat global on the same tensor,
  and its hook order (rotation before the smoothing scale) is the one this stage was designed to
  avoid. The two are configured in different places (`quant.rotation.transforms` versus
  `quant.wgts.rotation.includes`) and produce different cache components (`rotate.*` versus
  `w.rot.*`).
- **`nn.Linear` only, `in_features % G == 0`.** The planner refuses anything else at config time.
