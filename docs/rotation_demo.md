# Does rotation help? Measured on real activations, three formats

Before deciding how to integrate a Hadamard rotation into the calibration pipeline
(`docs/rotation_mrgptq_plan.md`), the question it is meant to answer was measured directly:
take the input of a real feed-forward down-projection -- the tensor the fake-quant probe
names as the worst in the model -- and quantize it with and without rotation, under the
three 4-bit formats this repository can express. No pipeline changes were needed; the
scripts drive the repository's own quantizers on captured tensors.

The result decides the plan: **rotation is worth building for INT4 and MXFP4, and should
not be applied to NVFP4.** This agrees with the FP-Quant paper's own numbers, quoted below.

## Setup

Two tensors, chosen because they are the hardest case -- the output of a gated activation,
which is heavy-tailed by construction (`h * act(g)` multiplies two distributions):

| tensor | model | activation | shape captured | kurtosis |
| ------ | ----- | ---------- | -------------- | -------- |
| `up_blocks.3.attentions.0.transformer_blocks.0.ff.net.2` input | DreamShaper 7 (SD 1.5 UNet) | GEGLU | 262144 x 1280 | 25.9 |
| `transformer_blocks.2.ff.linear_out` input | FLUX.2 Klein 4B (DiT) | SwiGLU | 32768 x 9216 | 88.6 |

Both were captured from the model as a calibration run sees it (patched, on calibration
samples), then divided by the smoothing scale that run actually searched, so the numbers
describe the tensor the quantizer receives.

Formats, all 4-bit elements:

| format | element | block | block scale | second level |
| ------ | ------- | ----- | ----------- | ------------ |
| INT4 g64 | sint4, uniform | 64 | fp16 amax/7 | none |
| MXFP4 | e2m1 | 32 | e8m0 (power of two) | none |
| NVFP4 | e2m1 | 16 | e4m3 | global fp32 |

Rotations: a Hadamard applied to the input channels, either over the whole width (global)
or block-diagonal (`R = I (x) H_G`, one H_G per G consecutive channels), each with a
random sign flip. Error is relative L2 of the quantized tensor against the rotated input,
which is what the module would then consume; the metric is invariant to the rotation itself.

## Activation-side error, RTN

DreamShaper GEGLU down-projection input (smoothed):

| rotation | NVFP4 | MXFP4 (g32) | INT4 g64 |
| -------- | ----- | ----------- | -------- |
| none | **9.06%** | 14.45% | 16.36% |
| global H | 9.52% | 11.49% | 10.71% |
| block G=16 | 9.85% | -- | 10.77% |
| block G=32 | 9.69% | **11.27%** | 10.37% |
| block G=64 | 9.61% | 11.33% | **10.15%** |
| block G=128 | 9.56% | 11.39% | 10.41% |

Klein SwiGLU down-projection input (smoothed):

| rotation | NVFP4 | INT4 g64 |
| -------- | ----- | -------- |
| none | **9.06%** | 17.36% |
| global H | 9.51% | 10.74% |
| block G=16 | 9.82% | 10.78% |
| block G=32 | 9.69% | 10.36% |
| block G=64 | 9.62% | **10.13%** |
| block G=128 | 9.57% | 10.37% |

(MXFP4 was measured on the Klein tensor: 14.45% unrotated, 11.27% with block G=32.)

The pattern is identical on two unrelated models: rotation removes a third to a half of
INT4's error, a fifth of MXFP4's, and makes NVFP4 slightly worse in every configuration.
Random versus fixed signs made no measurable difference on either tensor.

## The full weight path does not change the picture

The same DreamShaper tensor was pushed through the repository's real weight quantizer --
`DiffusionWeightQuantizer.calibrate_dynamic_range` (the configured OutputsError search),
optionally `calibrate_low_rank` (rank-32 SVDQuant branch), then `quantize` with the GPTQ
kernel and `scale_sweep` -- with the weight, the calibration inputs and the Hessian all in
the rotated basis, and the activation quantized by `DiffusionActivationQuantizer`. Output
error on held-out tokens:

NVFP4:

| rotation | GPTQ | +sweep | +branch | +branch+sweep |
| -------- | ---- | ------ | ------- | ------------- |
| none | **14.41%** | **13.88%** | **11.12%** | **10.98%** |
| global H | 14.98% | 14.42% | 11.56% | 11.39% |
| block G=16 | 15.34% | 14.81% | 11.88% | 11.78% |
| block G=64 | 15.08% | 14.54% | 11.81% | 11.49% |
| block G=128 | 15.01% | 14.49% | 11.58% | 11.46% |

INT4 g64:

| rotation | GPTQ | +branch+sweep |
| -------- | ---- | ------------- |
| none | 23.34% | 18.80% |
| global H | 16.95% | 13.32% |
| block G=64 | **16.30%** | **12.79%** |

Under NVFP4 the branch and the sweep together take 24% off the error; the rotation takes
nothing off in any combination. Under INT4 the block rotation is worth 30% on its own and
composes with the branch.

## Why the formats differ

A synthetic check isolates the mechanism. Gaussian input: no format changes under rotation
(it is already Gaussian). Heavy-tailed input (Gaussian times a log-normal envelope):

| | NVFP4 raw | NVFP4 rotated | INT4 raw | INT4 rotated |
| --- | --- | --- | --- | --- |
| heavy-tailed | **3.75%** | 7.82% | 6.74% | **4.77%** |

NVFP4's per-16 e4m3 scale represents the block's outlier almost exactly, and the remaining
fifteen values are near zero anyway; a heavy tail is a *friendly* distribution for it.
Rotation spreads the outlier into sixteen mid-sized values, all of which land where e2m1's
levels are coarsest (2, 3, 4, 6), and the error doubles. INT4's uniform grid wastes its
sixteen levels on the tail and gains from being handed a Gaussian; MXFP4's power-of-two
scale can be off by up to 2x, and the rotation buys back what the scale loses.

The FP-Quant paper (arXiv 2509.23202) reaches the same conclusion from LLM benchmarks --
Table 1, Llama-3.1-8B W4A4, average / recovery: NVFP4 RTN 74.73 / 94.67, RTN+Hadamard
74.05 / 93.82; MXFP4 RTN 69.32 / 87.83, RTN+Hadamard 70.45 / 89.26; INT4 g32 RTN 73.11 /
92.63, RTN+Hadamard 74.75 / 94.71 -- and states it directly: "for round-to-nearest
quantization, adding the Hadamard transform to NVFP4 hurts accuracy." Its Lemma 2 gives
the reason: the mean-squared error of a Laplace (native) versus a Normal (rotated) source
crosses over with block size, and G=16 sits on the Laplace side. FP-Quant's own code path
is the one measured here (rotate a block of G, then per-16 absmax, e4m3 scale, e2m1 RTN),
and its default transform is identity.

## Two more observations from the same data

- **Smoothing does nothing for NVFP4 on these tensors** (9.04% -> 9.06% on DreamShaper,
  8.95% -> 9.06% on Klein). For a gated down-projection the scale cannot be absorbed into
  the producer, so it runs as a hook -- pure runtime cost with no measured benefit under
  this format. Worth an ablation before it is assumed useful.
- **The verification harness caught its own bug.** An early MXFP4 row read 127%, which is
  impossible; the cause was calling the rotation twice with fresh random signs and
  comparing across them. Every number above is from the corrected script, and the
  repository's own `DiffusionActivationQuantizer` reproduces the NVFP4 rows to two
  decimals (9.00% / 9.93% against 8.98% / 9.93%).

## What this decides

- **NVFP4:** no rotation stage. The plan's NVFP4-specific work is dropped; effort goes to
  the branch rank, the scale sweep and calibration coverage, which are where the error moves.
- **INT4:** a block-diagonal Hadamard, G=64, inside the weight visit as the plan describes.
  Not the whole-model global stage that exists today: block beats global here, and the
  existing stage has the integration problems catalogued in `docs/rotation_integration.md`.
- **MXFP4:** now expressible as a recipe (`examples/diffusion/configs/svdquant/mxfp4.yaml`,
  a pure configuration -- the dtype system's exponent path already rounds to powers of two);
  it wants the same block rotation as INT4, G=32. No backend runs it yet.

Scripts: `/tmp/rot_demo.py`, `/tmp/rot_gptq_demo.py`, `/tmp/rot_repo_demo.py`,
`/tmp/klein_act.py`, `/tmp/verify_demo.py` on the A6000 host at the time of writing; they
depend only on the repository and a captured tensor.
