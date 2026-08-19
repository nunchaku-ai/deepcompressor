# DeepCompressor 2

**A post-training quantization framework for diffusion models, rebuilt around one question: how hard is it to bring up the *next* model?**

DeepCompressor 2 is a heavily refactored fork of [MIT-HAN-Lab's DeepCompressor](https://github.com/mit-han-lab/deepcompressor), the toolkit behind [SVDQuant](https://arxiv.org/abs/2411.05007) and the Nunchaku inference engine. It keeps the quantization algorithms that made the original valuable — SVDQuant low-rank compensation, projection smoothing, GPTQ, NVFP4/INT4 recipes — and rebuilds the machinery around them so that quantizing a **new** diffusion model is a plugin you write, not a fork you maintain.

This fork grew out of using the original in production. Bringing up model after model, the same difficulties kept turning out to be architectural rather than incidental — every new architecture meant edits threaded through the calibration internals, and the assumptions that made those edits necessary were the same ones that capped how large a model could be quantized at all. Patching around them stopped being worthwhile. Upstream has also been unchanged since March 2025 (`69f3473`), so the fixes had nowhere to go but a fork.

**Scope: diffusion models.** Image and video DiTs are what this framework is built, tested, and gated for. The LLM quantization app inherited from upstream is still in the tree — it is what quantizes a pipeline's text encoders — but it is not a supported target of this fork for now.

---

## Why this fork exists

The original DeepCompressor is excellent at what it was built for: quantizing a known set of image models on hardware that fits them. Growing it to new, larger, differently-shaped models kept hitting the same walls:

| Problem in the original | What DeepCompressor 2 does about it |
|---|---|
| **Single-GPU only.** The original ships no distributed code at all — no `torch.distributed`, no collectives, no launcher. One process, one card, however long it takes, and however little of the model fits. | **Every calibration stage runs across ranks.** Sample sharding splits the calibration set — each rank forwards its own slice and the activations gather back through mmap'd file shards, so the full set stays available at roughly the host cost of one copy. On top of that, three axes divide the *search* itself, one per stage and each a plain boolean: `smooth.task_parallel` splits the smoothing candidates, `low_rank.task_parallel` splits the SVD branches (on an automatically chosen axis — by group, or by sample when one group dominates the block), and `kernel_gptq.task_parallel` gives each key module of a block to a different rank. The GPTQ axis is exact rather than approximate, and none of them change cache paths, so a run can move between one GPU and many and still reuse what it computed. Wall-clock and per-rank memory both fall with the rank count. |
| **The whole model had to be resident, per rank.** Four ranks × a 60&nbsp;GB model plus activations exceeds any reasonable host, and forked DataLoader workers silently multiplied the bill via copy-on-write. | **A three-tier weight pipeline.** Weights live on disk as memory-mapped safetensors (`WeightStore`), blocks stream through the device one at a time (`offload_layers`), and every mutated layer is committed back to a disk overlay after its visit. Calibration samples shard across ranks and gather back through file shards. Host memory stays flat regardless of model size. |
| **Calibration search was slow and memory-hungry at scale.** Every low-rank branch went through an exact float64 SVD — 43&nbsp;seconds on a 13824×4608 weight, run dozens of times per module by searches that only rank the result and throw it away. Reference outputs for the error search were held in memory in full: gigabytes per block on long-sequence models. | **A search that stops paying for what it discards.** Randomized SVD at a precision matched to the caller: 74&nbsp;ms instead of 43&nbsp;s for a factorisation that is only scored and thrown away, exact quality kept for the one that actually ships. Reference outputs are recomputed rather than held, trading a forward pass for gigabytes. Together with the rank parallelism above, a calibration that took a day comes back in hours. |
| **Every new model meant invasive edits scattered across the whole framework.** Model structure, calibration flow, and activation caching were interwoven with assumptions about specific architectures (dual-stream blocks, spatial images, short prompts) — bringing up a model that broke any assumption meant patching structs here, the calibration loop there, the cache layout somewhere else, and carrying those patches forever. | **A plugin system.** A model is described by one plugin class declaring its layouts — where its blocks are, how its attention is shaped, what to cache, how a block is replayed. The core never changes, and the patches have nowhere to accumulate. See [`docs/adding_a_new_model.md`](docs/adding_a_new_model.md). |
| **Failures were silent and surfaced far from their cause.** A branch cache written against a different model structure applied cleanly to the modules it covered and left the rest to fail dozens of frames later as `eval_inputs should not be None`. A module no quantization key reached was left in full precision, unreported. | **Guards that name the real problem.** Every assumption is checked where it is made, and the message says what broke and what to do: a stale branch cache reports which branches it fails to cover and that regenerating is the fix; unkeyed modules are listed before quantization starts; per-rank forward arguments are fingerprinted and compared across ranks; a resumed checkpoint is refused unless its configuration fingerprint matches; the weight store verifies every parameter it rebases rather than silently reverting a loader's work. |
| **Adaptation work was hard to hand off** — to a new teammate or to a coding agent. Getting a model running meant reading calibration internals to know which of a dozen files to touch, and a wrong guess failed quietly, hours in. | **A codebase meant to be worked on by agents.** One declarative plugin file is the whole contract for a new model; the layered architecture keeps each pass's inputs and outputs explicit; failures are loud and local, so an agent iterating unattended gets a real error to act on instead of a plausible-looking wrong result. 485 unit tests and bit-exact A/B harnesses make "did that change anything?" a question with an answer. |
| **A five-hour calibration stage that died at block 37 restarted from block 0.** | **Block-level resume.** Every pass records each block's result as it finishes, guarded by a configuration fingerprint. Set `resume:` in the run config; an interrupted run continues at the block it died in. |
| **Cache-warm runs silently differed from cache-cold runs** — deterministically, on 160 of 238 tensors, because cached scales were re-applied on a different device than they were searched on, and bf16 arithmetic is not device-invariant. | **Bit-exact determinism.** Apply loops run in the same device-residency context as search loops (`apply_on_device`, default on). A warm run now reproduces its cold run bit for bit — verified tensor-by-tensor. |
| **Rebuilding a saved model relied on ordering magic**: re-run calibration appliers (wrong weights, right hooks), then count on `load_state_dict` to overwrite the damage. One step out of order produced pure noise. | **An explicit rebuild contract.** `rebuild = load weights + apply_smooth_runtime + apply_branch_runtime`, in any order. The runtime half of each stage (hooks, attributes) is applied without touching weights, and the contract is pinned by unit tests. |
| **The last-level scale was rounded, not chosen.** NVFP4 stores its per-16 scale as FP8-E4M3, and the original picks it by rounding `amax/span` to the nearest representable value — nearest in *scale* space, which is not the same as smallest loss for the tensor being quantized with it. | **An FP8 scale sweep.** `scale_sweep` enumerates every representable FP8-E4M3 value and keeps the per-group argmin, judged by the same quantizer the kernel uses: 3–12% lower module output error under GPTQ, 16–22% under RTN, 1.3% lower end-to-end output error in an A/B probe. `scale_sweep_imatrix` weights the search by per-channel input second moments — measured against both llm-compressor's `\|dw\|³` objective and ModelOpt's block `local_hessian`, it wins under RTN (up to 47%) but collides with GPTQ's own error compensation, so weights-only recipes want it on and GPTQ recipes want the plain sweep. Both default off. |
| **When quality dropped, there was nothing to look at.** A bad quantization was a number in a log; finding *which* module hurt meant ad-hoc scripts. | **Per-module visual diagnostics.** `tools/diffusion/probe_fakequant.py` renders an HTML report with per-module figures in the style of the SVDQuant paper — each projection's weight distribution, quantization error, and low-rank compensation, compared against what that module actually computes — plus the scalar tables that separate a marginal module from a broken one. |
| **God files.** An 870-line driver that also built pipelines and quantized text encoders; one module doing five unrelated jobs. | **A layered architecture.** Model structure (`nn/`) ← calibration passes (`quant/`) ← stage IO (`stage_io.py`) ← a driver that only orchestrates. Every stage persists through one `StageArtifact` protocol (resolve → store → publish). |

The proving ground was a 60&nbsp;GB-class video DiT — MiniMax H3, 5-second 768p text/image-to-video — taken end to end through NVFP4 on 46&nbsp;GB cards, and checked by generating video from the quantized weights and watching it beside the BF16 original.

Every refactor step above was gated the same way: the full test suite, plus a bitwise A/B — the quantized artifacts before and after each change compare equal, key by key, byte by byte. The quantization *numerics* of the original are preserved (with the single, deliberate, flag-gated exception of the warm-run determinism fix).

## What it does

- **Weight quantization**: NVFP4 / INT4 / INT8 (and MXFP4, fake-quant only) with SVDQuant low-rank branches, projection smoothing (SmoothQuant-style grid search), GPTQ with optional per-rank task parallelism, and an FP8-E4M3 scale sweep that picks the last-level scale by reconstruction error instead of by rounding.
- **Block Hadamard rotation at the quantization boundary** (`quant.wgts.rotation`, after [FP-Quant](https://arxiv.org/abs/2509.23202)'s micro-rotation): every `G`-wide block of a target's input channels is rotated by one Hadamard — `W ← W·M` folded once, `x ← x·M` by a hook placed after the smoothing scale and before the low-rank branch — so the range search, the branch and GPTQ all work in a basis where a heavy-tailed input (the GEGLU/SwiGLU down projection) is closer to Gaussian, and the Hessian is already `MᵀHM`. It differs from upstream's `quant.rotation` in every way that matters for a saved checkpoint: block-wise (`G` = 64 for INT4, 32 for MXFP4) rather than one full-width transform per hidden dimension, applied *after* smoothing rather than before it, recorded per module in `rotate.pt` and rebuilt from that record instead of recomputed from the config, and refused for NVFP4, where it measures worse. On DreamShaper 7 INT4 the rotated modules' output error goes 14.2% → 8.1% and the worst module in the model 18.1% → 13.3%; see [`docs/rotation_stage.md`](docs/rotation_stage.md). Fake-quant only until an inference engine grows the online rotation.
- **Activation quantization**: FP4 / FP8 / INT with per-group scaling, calibrated from the same streamed pass.
- **Multi-GPU calibration, every stage**: sample sharding across ranks for all passes, plus three task-parallel axes — smoothing candidates, low-rank SVD branches, GPTQ key modules. The GPTQ axis is exact by construction (a block's key modules are independent under GPTQ, each building its Hessian from its own cached input); sample sharding was verified bitwise against a single-rank run on FLUX.2 Klein. This is the difference between a model being quantizable and not.
- **Models larger than the device**: memory-mapped weights on disk, one block resident at a time, host memory flat regardless of model size.
- **Faithful evaluation**: fake-quant checkpoints rebuild exactly, so quality can be judged with videos/images generated from the quantized weights before committing to an inference engine.
- **Visual diagnostics**, two kinds. Before quantizing, an **outline viewer** answers "did I write this plugin correctly?" — every module of the denoiser on one page, each quantizable one carrying its quantization config and its scale group (the set of modules reading one input tensor, and therefore forced onto a single smoothing scale):

  ```bash
  python -m tools.diffusion.model_outline \
    examples/diffusion/configs/model/flux2-klein.yaml \
    examples/diffusion/configs/svdquant/nvfp4.yaml \
    --output reports/klein-outline.md \
    --json tools/graph_viewer/data/flux2-klein.json
  ```

  ```bash
  python -m tools.graph_viewer.bundle_outline flux2-klein -o reports/klein-outline.html
  ```

  The second command folds the payload into the page, so the result is a single file that opens from disk — which matters, because "is this new plugin's structure right?" is a question you ask someone else. See [`docs/model_outline.md`](docs/model_outline.md).

  After quantizing, a **fake-quant probe** renders per-module figures in the style of the SVDQuant paper, for any set of saved checkpoints:

  ```bash
  python -m tools.diffusion.probe_fakequant \
    examples/diffusion/configs/model/flux2-klein.yaml \
    examples/diffusion/configs/svdquant/nvfp4.yaml \
    --checkpoint nvfp4=runs/.../model \
    --sample 0 \
    --output reports/klein-probe.html
  ```

  `--checkpoint` and `--sample` repeat: give several and every checkpoint is measured on every sample into a single page — which module hurt, whether its low-rank branch absorbed the outliers, and what a different recipe actually moved are a dropdown away, not a rerun. Two checkpoints that need different configs are probed separately and their `measurements.json` merged with `--redraw`. See [`docs/probe_fakequant.md`](docs/probe_fakequant.md).

### Models in tree

| Plugin | Model |
|---|---|
| `flux` | FLUX.1 dev / schnell |
| `flux2_klein` | FLUX.2 Klein (4B / 9B, distilled variants) |
| `qwenimage` | Qwen-Image |
| `minimax_h3` | MiniMax H3 text/image-to-video (the framework's stress test) |
| `seedvr2` | SeedVR2 video restoration (registered on demand via `import_plugin`, not a builtin) |
| `zimage` | Z-Image — main stack quantized; the two refiner stacks are declared as extras and kept at embed precision, because the struct vocabulary holds two block stacks and Z-Image has three parallel ones |
| `sd_unet` | Stable Diffusion 1.5 / SDXL / SDXL-Turbo — the UNet families, routed through the plugin front door onto the UNet struct machinery. The shipped recipe quantizes what Nunchaku's SDXL engine can run low-bit — the linears inside the transformer blocks — and keeps the resnet convolutions (57% of SD 1.5's parameters) and cross-attention K/V in full precision, as the engine does. Nunchaku supports SDXL; SD 1.5 has no engine target yet |
| `generic` | Anything diffusers can describe with standard block stacks |

Plus the upstream recipes for SANA, PixArt-Σ, and SD3 families.

## Quickstart

```bash
git clone https://github.com/lantudou/deepcompressor2.git
cd deepcompressor2
pip install -e .
```

Quantize FLUX.2 Klein to NVFP4 with SVDQuant + GPTQ:

```bash
python -m deepcompressor.app.diffusion.ptq \
  examples/diffusion/configs/model/flux2-klein-9b-distilled.yaml \
  examples/diffusion/configs/svdquant/nvfp4.yaml \
  examples/diffusion/configs/svdquant/gptq.yaml \
  --save-model ./klein-nvfp4/
```

The run writes `model.pt` (fake-quantized weights), `scale.pt` (export scales), and the stage caches (`smooth.pt`, `branch.pt`, `wgts.pt`) that make every later run of the same configuration warm.

### The knobs that matter for large models

```yaml
# your-run.yaml — overlay on top of the model + recipe configs
resume: ./run-checkpoints          # block-level resume for every calibration pass
quant:
  calib:
    num_workers: 0                 # forked loader workers + weight mutation = COW memory explosion
    offload_layers: true           # stream blocks through the device; host holds the rest
    sample_sharding: true          # split calibration samples across ranks, gather via file shards
    weight_store_checkpoint: /path/to/model/transformer   # weights stay on disk, mmap'd
    weight_store_scratch: ./ws-scratch                     # per-stage overlays, committed per layer
```

Launch multi-GPU with `torchrun --nproc_per_node=4 -m deepcompressor.app.diffusion.ptq ...` — sample sharding and GPTQ task parallelism activate from the same configs.

## Adding a new model

The point of the whole exercise. A model plugin declares *what the model is*; the framework supplies *what quantization does*:

```python
class MyModelPlugin(DiffusionModelPlugin):
    # how to build/extract the denoiser
    def build_pipeline(...): ...
    def extract_model(...): ...
    # what the structure looks like
    def dit_model_layout(...): ...        # which modules are "the blocks"
    def attention_layout(...): ...        # how q/k/v/out are arranged
    # how calibration data flows
    def block_replay_layout(...): ...     # how a block re-runs on cached inputs
    def activation_cache_layout(...): ... # what to record around attention
```

Only implement what your model needs — layouts you do not declare fall back to diffusers conventions. The [walkthrough](docs/adding_a_new_model.md) covers the full surface, including transformer-only variants (bare `nn.Module`, merged adapters, custom datasets) and graph transforms for models whose projections should be fused before quantization ([`docs/graph_export.md`](docs/graph_export.md)).

Then read your plugin back before spending a GPU-hour on it. The outline viewer above renders what the framework *understood* — every module, which ones it will quantize, under what config, grouped by the input tensor they share. A layout declared wrong shows up there as a projection in the wrong group or a module with no quantization config, in seconds, instead of as a bad number after a five-hour run.

The H3 plugin (`deepcompressor/app/diffusion/models/minimax_h3.py`) is the maximal worked example: a video DiT with a token refiner, packed variable-length sequences, its own calibration prompt shape, and a VAE whose decode had to be tiled — all expressed in the plugin, none of it in the core.

## Documentation

| Document | What it answers |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | The entry point for a coding agent (or a new engineer) landing in this repository: repo map, workflow, invariants, traps |
| [`docs/adding_a_new_model.md`](docs/adding_a_new_model.md) | How to write a model plugin, end to end |
| [`docs/architecture.md`](docs/architecture.md) | How the system is put together — layers, the life of a run, stage IO, memory, parallel axes |
| [`docs/large_models.md`](docs/large_models.md) | Quantizing a model larger than the GPU: which knob for which symptom |
| [`docs/graph_export.md`](docs/graph_export.md) | Drawing the graph the calibrator sees, before and after the transforms |
| [`docs/model_outline.md`](docs/model_outline.md) | The outline viewer: every module of the denoiser with its quantization config, scale group and provenance, before a run |
| [`docs/probe_fakequant.md`](docs/probe_fakequant.md) | The fake-quant probe: running it, reading the page, comparing checkpoints, what the numbers mean |
| [`docs/rotation_stage.md`](docs/rotation_stage.md) | The block Hadamard rotation stage: when it helps, how to turn it on, what it writes, how it rebuilds |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Symptom to cause, indexed by the actual error text |

## Relationship to the original DeepCompressor

- **Lineage**: forked from [mit-han-lab/deepcompressor](https://github.com/mit-han-lab/deepcompressor) at v0.1.0; upstream history is preserved in this repository.
- **Compatibility**: configuration format, recipe files (`svdquant/nvfp4.yaml`, `svdquant/gptq.yaml`, ...), and artifact layout (`model.pt` / `scale.pt` / stage caches) are carried over. Quantization numerics are bit-preserved through the refactor, with one intentional change:
- **`quant.calib.apply_on_device`** (default `true`) makes cache-warm runs bit-identical to cache-cold runs. To reproduce artifacts produced by the original code (or this fork's history) from their stage caches, set it to `false`.
- **`quant.wgts.rotation`** is new and off by default; with it off, every path is unchanged and every existing cache path resolves as before. Upstream's model-wide `quant.rotation` stage is still there and still does what it did.
## Acknowledgements

- [**mit-han-lab/deepcompressor**](https://github.com/mit-han-lab/deepcompressor) — the quantization science this fork is built on: SVDQuant, the smoothing search, the NVFP4 recipes. This fork is about the engineering around it.
- [**vllm-project/llm-compressor**](https://github.com/vllm-project/llm-compressor) — its sequential, layer-at-a-time calibration pipeline is the design the streaming/offload architecture here follows: hold one block on the device, calibrate it against cached activations, move on.
- [**NVIDIA/TensorRT-Model-Optimizer**](https://github.com/NVIDIA/TensorRT-Model-Optimizer) — its approach to memory-bounded PTQ on models larger than the device informed the disk-backed weight store and the commit-after-visit overlay design.
- [**IST-DASLab/FP-Quant**](https://github.com/IST-DASLab/FP-Quant) ([arXiv:2509.23202](https://arxiv.org/abs/2509.23202)) — the block-level Hadamard rotation at the quantization boundary (`quant.wgts.rotation`) follows its MR-GPTQ construction: rotate each `G`-wide block of the input, quantize the rotated weight with an error-compensating loop whose Hessian is built from rotated activations, and keep the rotation as a per-module record. Its paper's finding that the rotation costs accuracy under NVFP4 while helping wider-scaled formats is what this fork measured again and turned into a refusal.

If you use this, cite the SVDQuant authors:

```bibtex
@inproceedings{li2024svdquant,
  title={SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models},
  author={Li*, Muyang and Lin*, Yujun and Zhang*, Zhekai and Cai, Tianle and Li, Xiuyu and Guo, Junxian and Xie, Enze and Meng, Chenlin and Zhu, Jun-Yan and Han, Song},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}
```

## License

[Apache 2.0](LICENSE), same as upstream.
