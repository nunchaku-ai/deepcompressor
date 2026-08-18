# Rotation and the rest of the pipeline

Rotation is the one calibration stage in this fork that does not go through the block loop. This
document says what that costs, question by question, and which of the answers have to be fixed
before `quant.rotation.transforms` can be set to anything non-empty.

Nothing here has ever run: `transforms` is empty in every shipped recipe, so
`DiffusionQuantConfig.__post_init__` sets `rotation = None` (`app/diffusion/quant/config.py:66`) and
`ptq()` skips the stage. Every finding below is about the first run that does not skip it.

## What rotation does, and why it sits outside the visit loop

`rotate_diffusion` (`app/diffusion/quant/rotate.py`) makes a model's activations easier to quantize by
mixing its channels. Two mechanisms, with different consequences downstream:

- **Folded, both sides.** For an attention head rotation (`rotate.py:76-92`) the matrix `R` is folded
  into `v_proj`'s output rows and into `o_proj`'s input columns. Attention mixes tokens, not channels,
  so `R` passes through it and `O R · Rᵀ V = O V`. Nothing survives to inference time; the model's
  state dict is the whole story.
- **Folded on one side, hooked on the other.** For `hadamard_in_channels`
  (`calib/rotate.py:98-116`) the Hadamard `H` is folded into the target's weight (`W ← W H`) and the
  matching `x ← x H` is installed as a `HadamardTransformHook` pre-forward hook. Half of this
  transform is a weight and half of it is a live Python object. That asymmetry is the source of most
  of what follows.

It sits outside `iter_layer_activations` because it needs no activations. It is a closed-form
weight edit, so it walks the model itself. The cost is that it also skips everything the driver
does on the way past: residency, the weight-store commit, the per-block resume record.

`rotate_diffusion` is called once, at `app/diffusion/ptq.py:167-173`, before smoothing.

---

## 1. Weight store: does a later commit revert the rotation?

**No — CONFIRMED, and only because `_commit_layer` writes before it restores.**

`attach_weight_store` runs during model build (`app/diffusion/pipeline_setup.py:315-317`), so by the
time `ptq()` calls `rotate_diffusion` every host-resident parameter is a memory-mapped view of the
original checkpoint. `hadamard_in_channels` rebinds `module.weight.data` to a fresh tensor
(`calib/rotate.py:109-115`), which is a private anonymous copy: the view is gone.

Measured on a toy model with a real `WeightStore`:

```
attach: swapped 8, skipped []
is_view before rotate: True
is_view AFTER rotate: False
```

The first `_commit_layer` for that block (`app/diffusion/quant/store_setup.py:96-126`) then does
`writeback` at line 122 and `restore` at line 126, in that order. The writeback persists the layer as
memory holds it — rotated — to the stage overlay, and the restore resolves to the file it just wrote:

```
restored 4 views; rotation preserved: True; is_view now: True
```

So the rotation survives, and the mechanism that saves it is exactly the invariant the `_commit_layer`
docstring was written for: *"the only version a restore may resolve to is the one this commit just
wrote."* The same experiment with the writeback removed reverts the weight to the original checkpoint:

```
restore-without-writeback preserves rotation: False; reverted to original: True
```

Rotation is therefore a second, unrelated case of the bug that rule already prevents. It is worth
saying explicitly in that docstring, because the rule currently reads as being about *earlier passes*
that bypass the iterator, and rotation is not a pass at all.

Two residual costs, both real:

- The store's stage list `_WEIGHT_STORE_STAGES` (`store_setup.py:31`) has no `rotate` entry, so a
  rotated block stays a private anonymous copy until the *first calibration pass* commits it. With
  `offload_layers` on and a 60 GB model that is the whole model held privately across the gap between
  `ptq.py:170` and the first commit in the smoothing pass.
- Modules the block loop never visits — `skip_pre_modules` and `skip_post_modules` default to true —
  are never committed at all, so they stay private for the life of the run. `rotate_diffusion`
  touches every `nn.Linear` in the model (see §2), not just the ones inside transformer blocks.

**Fix would touch:** `_WEIGHT_STORE_STAGES` and a `rotate` overlay written by `rotate_diffusion`
itself, or — simpler — `rotate_diffusion` calling `store.materialize` / `writeback` / `restore` per
block. Either way rotation stops being invisible to `store_setup.py`.

## 2. Offload and residency: does rotation respect them?

**No integration at all — CONFIRMED.**

`rotate_diffusion` collects every `nn.Linear` in the model into one dictionary and converts all of
them to `float32` up front:

```python
size += m.weight.numel() / 1e9                                  # rotate.py:46
for linear in linears.values():                                 # rotate.py:47-48
    linear.to(dtype=torch.float32, device="cpu" if size > 30 else None)
```

and moves every one of them back at the end (`rotate.py:120-121`). There is no `ModuleResidency`
here; `nn/residency.py` is not imported by this file.

What that means concretely:

- **It holds the whole model, in `float32`, simultaneously.** For a bf16 checkpoint that is 2× the
  checkpoint in anonymous memory — 120 GB for the 60 GB model the offload path exists to handle — on
  top of the mapped checkpoint. The round trip through `float32` and back is value-preserving for
  bf16 and fp16, so the conversion buys precision in the fold and costs a full extra copy of the model.
- **The `size > 30` threshold counts parameters in billions, not bytes.** A 60 GB bf16 model is 30 B
  parameters, i.e. exactly at the boundary; a 12 B model takes `device=None` and doubles *in place*,
  which on a resident (non-offloaded) GPU run is the whole model at fp32 on the card.
- **Where the weights end up is wherever they started.** `devices[n] = m.weight.device`
  (`rotate.py:43`) is captured before anything moves, and restored at the end. Under `offload_layers`
  that is the host, so rotation does not itself pull blocks onto the device. That is the one thing it
  gets right, and it is incidental.

The sharper problem is the hook, not the weights. `HadamardTransformHook` holds `rhs` and `lhs` as
plain tensor attributes (`calib/rotate.py:42-50`). `iter_hook_owned_modules`
(`nn/residency.py:50-72`) only yields attributes that are `nn.Module`, so `move_module` does not
reach them. Measured:

```
iter_hook_owned_modules yields: []
hook.rhs device before move: cpu
param device after move_module: meta | hook.rhs device: cpu
```

CONFIRMED that the matrices are left behind by a residency move. What follows from it — that
`hardmard_transform`'s `x @ hadamard_rhs` (`utils/math/hadamard.py:56`) then sees a CUDA activation
and a CPU matrix and raises — is SUSPECTED only in the sense that it was not executed on a GPU here;
it is ordinary PyTorch device-mismatch behaviour. Under `offload_layers` the hook matrices are built
on the host (`device=devices[...]`, which is `cpu`) while the block runs on the device, so this is the
*first* thing a rotated offloaded run would hit, before any of the subtler findings.

**Fix would touch:** `nn/residency.py:50-72` — the hook scan has to yield tensor attributes as well
as module attributes, or `HadamardTransformHook` has to own a small `nn.Module` holding `rhs`/`lhs`
as buffers. The latter is closer to how the low-rank branch already does it, and is why
`iter_hook_owned_modules` only knows about modules.

## 3. Resume: applied once, or twice?

**Once — CONFIRMED for the default configuration. Not reproducible with `random: true`. No guard
either way.**

There is no rotation stage checkpoint, and there does not need to be one, because rotation is
reconstructed rather than resumed. Both paths:

- **Fresh build.** The model is rebuilt from the original checkpoint, and `attach_weight_store` wipes
  every stage overlay before attaching (`store_setup.py:80-82`), so the previous run's rotated
  weights are gone. `rotate_diffusion` applies the transform once. `HadamardMatrix.get`
  (`utils/math/hadamard.py:71-86`) is `scipy.linalg.hadamard` plus a fixed table, and is bit-identical
  across processes — verified by hashing the matrix in two separate interpreters.
- **`load_model`.** `ptq.py:167` rotates the freshly built model, and `ptq.py:232-241` then overwrites
  the weights with the saved (already-rotated) state dict. Net effect: the weights come from disk,
  rotated once, and the hooks come from the rotate call. Accidentally correct — but it depends on the
  saved matrix and the recomputed matrix being the same one, which nothing checks.

Double application is not idempotent and fails quietly rather than loudly. Applying
`hadamard_in_channels` twice to the same module leaves the weight *back at its original value* and two
hooks stacked on the module, because the scaled Hadamard is symmetric and orthogonal:

```
double-apply equals single: False | equals original: True | hooks now: 2
```

The model still computes the right function; it just is not rotated any more. A double rotation would
therefore show up as "rotation did nothing" rather than as garbage, which is a worse failure to
diagnose than a crash.

The reproducibility hole is `random: true`. `get_rotation_matrix` (`calib/rotate.py:120-133`) then
calls `random_hadamard_matrix`, which draws from the global torch RNG with no seeding of its own
(`utils/math/hadamard.py:41`). Two processes disagree:

```
unseeded run 1: random_hadamard_matrix(64) = e1bd6e7a6d765aab
unseeded run 2: random_hadamard_matrix(64) = 3de241a07c8b1945
```

They agree only because `DiffusionPtqRunConfig.__post_init__` happens to call
`diffusers.training_utils.set_seed(self.seed)` at `app/diffusion/config.py:175`, seven layers away
from the rotation:

```
seeded run 1: 5178260f21822e6d
seeded run 2: 5178260f21822e6d
```

That is a coincidence of the run config, not a contract. Anything that consumes the global RNG
between config construction and `ptq.py:170` — a loader initialising a missing tensor, a plugin —
shifts the stream and the resumed run rotates differently from the run whose caches it is reading.
The LLM side already treats this as a first-class problem: `app/llm/quant/config.py:373` writes
`seed.{seed}` into the cache directory name for a random rotation. The diffusion side writes only
`.rnd` (`app/diffusion/quant/config.py:180,313`).

**Fix would touch:** `get_rotation_matrix` — take an explicit generator seeded from the run's seed,
and put the seed in the cache name as the LLM config does. Cheap, and it turns "reproducible if
nothing else touched the RNG" into "reproducible".

## 4. Distributed: is the matrix identical on every rank?

**For the shipped default, yes — CONFIRMED. For `random: true`, only by the accident in §3 —
this is the finding to be loud about.**

Every rank runs `rotate_diffusion` independently; there is no broadcast and no assertion. Split by
mechanism:

- `hadamard_in_channels` → `HadamardMatrix.get` → deterministic. The class-level `_cache`
  (`utils/math/hadamard.py:69`) is per-process but keyed by `(n, scale, dtype, device)` and populated
  from `scipy.linalg.hadamard`, so a cache hit and a cache miss produce the same tensor. Hashed
  identically across two processes for both the power-of-two case (`k=1`) and the `k=12` case.
- `get_rotation_matrix(random=True)` → `random_hadamard_matrix` → global RNG, per §3.

If ranks did draw different head rotations, the failure is worse than a wrong answer: each rank
smooths and calibrates against its own weights, and then the *weight store silently papers over half
of it*. `_commit_layer` has only the main process write (`store_setup.py:121-122`) and every rank
restore to that file (`store_setup.py:126`), so at the first commit every rank's weights become rank
0's — after they have already produced divergent smoothing scales from divergent weights. The scales
and the weights would then disagree on every rank but rank 0, with nothing raising.

**Fix would touch:** `get_rotation_matrix` (explicit seed, per §3) plus a cheap
`assert_same_*`-style check at the rotation site, in the spirit of `assert_same_dataset_fingerprint`
(`app/diffusion/quant/layer_visit.py:156`). Hashing one matrix per distinct channel count and
all-gathering it costs nothing and converts a silent desync into a startup error.

## 5. Cache fingerprint: does a rotated run read an unrotated run's caches?

**The four stage caches: no — CONFIRMED. The `--resume` directory: yes — CONFIRMED, and that is a
hole.**

In `generate_cache_dirpath` (`app/diffusion/quant/config.py:193-232`) the rotation names are appended
to `quant_names` at lines 202-203, *before* any of the four directory paths are built from it:

```python
if self.enabled_rotation:                                                  # line 202
    quant_names.extend(self.rotation.generate_dirnames(prefix="rotate"))   # line 203
...
smooth_dirpath = os.path.join("smooth", *quant_names)                      # line 207
branch_dirpath = os.path.join("branch", *quant_names)                      # line 211
wgts_dirpath   = os.path.join("wgts",   *quant_names)                      # line 215
acts_dirpath   = os.path.join("acts",   *quant_names)                      # line 224
```

and `QuantRotationConfig.generate_dirnames` (`calib/config/rotation.py:45-54`) includes the sorted
transform list, not just an on/off flag. So `smooth.pt`, `branch.pt`, `wgts.pt` and `acts.pt` all move
when rotation is enabled or when its target set changes. The output directory moves too, through
`generate_calib_dirname` (`config.py:177-180`) and `generate_default_dirname` (`config.py:310-315`).

The resume checkpoints do not. `build_stage_checkpoints` (`app/diffusion/stage_io.py:135`) builds its
fingerprint from `config.generate_dirnames()`, and that method — `DiffusionModuleQuantizerConfig.
generate_dirnames`, `app/diffusion/quant/quantizer/config.py:361-388` — is composed only of the
weight, input and output quantizer names. Rotation is added *outside* it, by
`generate_cache_dirpath`. So a `--resume` directory written by an unrotated run passes the
fingerprint check of a rotated run, and `StageCheckpoint._read_manifest`
(`quant/stage_checkpoint.py:84-91`) accepts it. The per-block smoothing scales inside it were searched
against unrotated activations and would be applied to rotated weights.

This is a pre-existing weakness — smoothing settings are equally absent from that fingerprint — but
rotation is the first thing that changes the *weights* a resumed pass starts from, which is what makes
it matter.

**Fix would touch:** `stage_io.py:135`, to fingerprint on something that includes rotation and smooth
— the stage cache dirpath is the obvious candidate, since it already encodes exactly this.

## 6. Smoothing's absorber logic

**Absorption and a hooked Hadamard do not compose. CONFIRMED numerically, and CONFIRMED to be
reachable on the SD-UNet plugin.**

The algebra. Without rotation, smoothing is exact because `W·diag(s)` and `x/s` cancel, and it does
not matter whether `x/s` comes from a runtime hook or from dividing the producer's output rows —
those are the same tensor. With `hadamard_in_channels` they are not: the hook applies `H` to the
input *between* the producer and the target. The smoothing scale lives in the target's input basis,
which is the post-`H` basis; the producer's rows are in the pre-`H` basis; and `H·diag(1/s) ≠
diag(1/s)·H` for a dense `H`. Dividing the scale out of the producer therefore changes what the model
computes.

Measured on a rotated 16-channel linear with its producer, in float64:

```
rotation alone is function-preserving: True   (max err 2.2e-16)
ABSORBED preserves the function:       False  (max err 0.549, relative 0.486)
HOOKED preserves the function:         True   (max err 4.4e-16)
```

Hook order is what makes the hooked case work, and it works by luck of scheduling rather than by
design: forward pre-hooks fire in registration order, rotation registers at `ptq.py:170` and smoothing
registers later (`quant/smooth.py:187,228`), so `H` is applied first and the smoother divides the
already-rotated input. Any reordering of the stages breaks this silently.

The head rotation of §0 is *not* affected. Its `R` is folded into both `v_proj`'s rows and `o_proj`'s
columns, so the producer's rows already are the rotated channels and a scale divided out of them
lands on the same side of `R` as the scale multiplied into `o_proj`. Verified:

```
head rotation alone preserves the function:            True
head rotation + ABSORBED scale preserves the function: True (max err 4.4e-16)
```

The code does not know the difference. `_can_absorb` (`quant/smooth.py:55-64`) checks one thing —
`weight.shape[0] == channels` — and `_absorbers` (`quant/smooth.py:66-77`) asks the struct for
producers and checks nothing else. Neither consults `config.rotation`.

Whether the broken case is reached depends on the model, because the absorber for a `qkv_proj` or an
`up_proj` is the preceding norm (`nn/struct.py:360-398`, `nn/struct.py:712-722`) and most DiT blocks
use a modulated norm with no weight of its own. Checked across every builder in
`tests/test_diffusion_struct_construction.py`, asking whether the absorbers for the two
`hadamard_in_channels` targets pass `_can_absorb`:

```
flux, sd3, pixart, sana, zimage : no absorbers at all
wan, flux2, qwenimage           : absorber returned, _can_absorb False (no affine norm weight)
sd-unet                         : attn.q_proj -> True,  ffn.up_proj -> True
```

So the DiT families are safe by accident and the SD 1.5 / SDXL front door added in `e0d6520` is not.
`ffn.down_proj` is safe everywhere — `DiffusionFeedForwardStruct.scale_absorbers` returns `[]` for any
field other than `up_proj`, because an activation function sits in between — which is a different
reason from the GEGLU shape mismatch, and holds regardless of shapes.

**Fix would touch:** `_absorbers` in `quant/smooth.py`, which has to return `[]` for any group whose
target carries a `HadamardTransformHook`, forcing the runtime-hook path. That is not a fallback, it is
the only correct option: there is no producer-side edit that reproduces `diag(1/s)` applied after `H`.

## 7. Saving and rebuilding: the hook does not survive

**`model.pt` contains rotated weights and nothing that reconstructs the Hadamard. CONFIRMED, and this
is the most severe finding.**

`ptq.py:283` saves `model.module.state_dict()` after quantization, at which point the weights carry
`W ← W H`. The hook does not go with them. Measured on a rotated `nn.Linear`:

```
state_dict keys: ['bias', 'weight']
hook tensors present in state_dict: False
```

`rhs` and `lhs` are plain attributes of a Python object held in `_forward_pre_hooks`. They are not
parameters, not buffers, not children.

The fork's rebuild contract is stated in two places — `quant/lowrank.py:187-190` and
`quant/smooth.py:124-131` — as *"load the weight state dict + `apply_diffusion_smooth_runtime` +
`apply_diffusion_branch_runtime`, in any order"*. Smoothing has a runtime reapplier because it has the
same shape of problem: `W·s` reaches the state dict and `x/s` does not. Rotation has the same shape of
problem and **no equivalent function exists**. A grep for `hadamard` across the repository finds
`HadamardTransformHook` constructed in exactly one place, `calib/rotate.py:115`, inside
`hadamard_in_channels` — which also folds the weight. There is no way to install the hook without
re-rotating the weight, and no `apply_diffusion_rotate_runtime` to call.

The consequence: anything that rebuilds a model from `model.pt` outside the process that produced it
gets `W H` with `x` unrotated, and computes `x (W H)ᵀ = x Hᵀ Wᵀ` instead of `x Wᵀ`. That is not a
degradation, it is a different function, and nothing raises. The concrete consumer is
`backend/nunchaku/engine.py:523`, which loads `model.pt` directly and has no notion of a Hadamard.
`app/diffusion/infer_boogu_fakequant.py:208-210` writes and reads one too.

The in-process paths are fine, and it is worth being precise about why, because it explains how this
could ship unnoticed: the run's own evaluation in `main()` uses the live model with its hooks
attached, and the `load_model` path at `ptq.py:232` reloads into a model that `ptq.py:170` has already
rotated, so the hooks are there. Only a *rebuild elsewhere* is wrong.

**Fix would touch:** a new `apply_diffusion_rotate_runtime` in `app/diffusion/quant/rotate.py` that
walks the same structs against the same config and installs `HadamardTransformHook` without touching
weights — which requires splitting `hadamard_in_channels` (`calib/rotate.py:98-116`) into a fold half
and a hook half. Plus the rebuild contract in `lowrank.py` and `smooth.py` updated to name three
functions instead of two, and the export backends taught that a rotated checkpoint exists.

---

## What has to be fixed, in order

**Before rotation can be enabled at all:**

1. **§7 — the rebuild contract.** Split `hadamard_in_channels` into fold and hook, add
   `apply_diffusion_rotate_runtime`, and update the contract sentence in `quant/lowrank.py:187` and
   `quant/smooth.py:124`. Without this, every saved rotated model is silently wrong outside the
   process that made it, and the export backends have no way to be right.
2. **§6 — smoothing absorption.** `_absorbers` (`quant/smooth.py:66`) must refuse to absorb into a
   producer that feeds a hooked-Hadamard target. Reachable today on `sd-unet`; reachable on any model
   whose pre-norm is a plain affine `LayerNorm`. Half a percent of the code, ~50% output error.
3. **§4/§3 — seed the random rotation.** `get_rotation_matrix` (`calib/rotate.py:120`) must take an
   explicit seed rather than reading the global RNG, and the seed must appear in the cache name as it
   already does at `app/llm/quant/config.py:373`. Only bites `random: true`, which is not the default —
   but the failure is silent cross-rank desynchronisation, so the cost of leaving it is unbounded.
4. **§5 — the resume fingerprint.** `stage_io.py:135` must fingerprint on something that includes
   rotation, or a `--resume` directory from an unrotated run will be accepted.

**Only matters for large-model or multi-GPU runs:**

5. **§2 — the hook matrices and residency.** `iter_hook_owned_modules` (`nn/residency.py:50`) has to
   reach the hook's tensors, or `HadamardTransformHook` has to hold them in a module. This is the
   first crash a rotated `offload_layers` run hits, and it is a crash rather than a silent wrong
   answer, which is why it ranks below the four above.
6. **§2 — the `float32` conversion of the whole model.** `rotate.py:47-48` doubles the model in host
   memory for the duration of the stage. Convert per block, inside the block loop, rather than
   model-wide.
7. **§1 — a `rotate` overlay.** Add `"rotate"` to `_WEIGHT_STORE_STAGES` (`store_setup.py:31`) and
   have `rotate_diffusion` commit each block, so rotated weights return to file-backed views instead
   of waiting for the first calibration pass. Correctness is already fine; this is residency hygiene.
   While there, extend the `_commit_layer` docstring to name rotation as the second case its rule
   covers.
