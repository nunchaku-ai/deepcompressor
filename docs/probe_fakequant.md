# The fake-quantization probe

`tools/diffusion/probe_fakequant.py` rebuilds one or more fake-quantized checkpoints from disk,
runs each on one calibration sample, and writes one HTML page that says, per module, what
quantization did to it: how far the weight moved, how far the input moved, and how far the output
moved as a result. It is the tool that answers "which modules does this recipe hurt, and on which
side", and it is how every number in `docs/rotation_stage.md` and `docs/rotation_mrgptq_plan.md` §7
was measured.

The measurement is in `deepcompressor/nn/probe.py` (`FakeQuantProbe`), the diffusion wiring in
`deepcompressor/app/diffusion/probe.py`, the page in `deepcompressor/nn/probe_report.py`, and the
CLI in `tools/diffusion/probe_fakequant.py`. This document is about using them; the module
docstrings say why they are shaped the way they are.

## 1. What it answers

A generation-and-score evaluation says whether the quantized model is still good, slowly, at the
end, with one number that names no module. The probe answers the question before that one: for
every key module the configuration was supposed to touch,

- **what is attached** -- the hooks on the module, named by what they do (`input quantizer`,
  `output quantizer`, `low-rank branch`, `activation smoother`, `input rotation`), read off the
  model itself and not off the configuration that was meant to produce it. A module the recipe
  meant to quantize and left bare shows up here before any tensor is compared;
- **what it costs** -- three relative errors, measured locally and teacher-forced. Each module is
  run twice on the same input: once as it now stands, once as a reference with its original weight
  rebound and its quantizing hooks paused. The input is held fixed, so a number is that module's
  own contribution and not the drift it inherited from the modules before it. Drift makes every
  layer downstream of a bad one look bad; holding the input fixed points at the culprit.

The three errors, each `||quantized - reference|| / ||reference||`:

| column | quantized | reference | what it isolates |
| --- | --- | --- | --- |
| weight | the stored weight plus whatever the low-rank branch adds back (`_effective_weight`) | the weight the quantizer was given (see §6) | the weight quantizer alone |
| input | the tensor the module's arithmetic receives, after every pre-hook | the same tensor with the quantizing hooks paused | the input quantizer alone; zero when activations are not quantized |
| output | the module's output | the reference forward's output from the same raw input | the whole local effect: weight, input, and branch together. Not the sum of the other two |

Beside each: `dB` (`-20 log10` of the relative error, so 20 dB is 10%, 26 dB is 5%), `cos`
(cosine similarity, which separates a scaling error from a shape error), and `max` (the largest
single absolute error, which is what clipping shows up as).

What is *not* silenced for the reference matters as much as what is. The `activation smoother` hook
divides the input by the same scale that was folded into the weight, and the `input rotation` hook
applies the `M` that was folded into the weight as `W M`; both are part of the module's arithmetic
rather than an approximation of it. Pausing them would compare the module against something it never
was, and the modules with the largest smoothing scales would be reported as the most broken. So the
reference forward keeps them running and silences only the hooks `describe_hooks` marks as
`quantizing`: input and output quantizers and the low-rank branch. `_paused` in `nn/probe.py` is
the exact rule.

Two structural things the probe is also for:

- **Coverage.** A module quantized by neither an active quantizing hook nor an in-place weight
  replacement is reported as running in full precision (`is_quantized` in `ModuleProbe`; the page
  calls these "without a quantizing hook"). Weight quantization is not a hook -- the quantized weight
  is written into the module -- so the check reads the weight error too, not the hook count alone.
- **The rebuild.** Every checkpoint is rebuilt from the full-precision model through
  `ptq(load_dirpath=...)`, the same entry point a run uses, and never patched over the previous one.
  Applying a second checkpoint on top of the first would compound its weights onto already
  quantized ones and every number after that would be wrong with nothing to say so. Reloading is
  minutes; being quietly wrong is worse. A side effect is that the probe exercises the rebuild path
  itself -- weights + `apply_diffusion_smooth_runtime` + `apply_diffusion_rotation_runtime` +
  `apply_diffusion_branch_runtime` (`docs/architecture.md` §8) -- so a checkpoint that comes back
  from disk different from what was saved shows up as an error the run never had.

## 2. Running it

The positional configs are **the same configs the quantization run was given**, layered the same
way. The probe calls `prepare_denoiser` and `ptq` with them, and the caches it reads are keyed on
the configuration rather than the model: a model prepared even slightly differently would read a
cache written for a different set of modules. Anything the probe's own parser does not recognise is
handed to the configuration parser, so a run can be pointed at a different setting the same way a
quantization run is -- and, more to the point, made to match a cache that was written under
different settings.

DreamShaper 7, the INT4 g64 checkpoint from `docs/rotation_stage.md`, one sample:

```bash
python -m tools.diffusion.probe_fakequant \
    examples/diffusion/configs/model/sd1.5-dreamshaper-7.yaml \
    examples/diffusion/configs/svdquant/__default__.yaml \
    examples/diffusion/configs/svdquant/int4.yaml \
    examples/diffusion/configs/svdquant/gptq.yaml \
    runs/ds7/int4-s128-nk.yaml \
    --checkpoint int4=runs/ds7/int4-s128-nk-model \
    --sample 0 \
    --output reports/ds7-int4-nk-probe.html
```

Under `torchrun` the rebuild is distributed and the measurement is not: every rank holds a full
replica and the probe has no collective in it, so every rank measures the same thing and only the
main process writes. All ranks measure rather than idling because a rank parked in a collective
while the main one measures dies on a watchdog timeout, not on anything real.

| Option | Meaning |
| --- | --- |
| `configs` | positional; the run's configs. Not needed with `--redraw` |
| `--checkpoint LABEL=DIR` | a saved checkpoint directory (`model.pt` and its stage files) to rebuild. Repeatable. A bare `DIR` takes its parent directory's name as the label; `LABEL=` with nothing after it quantizes the setting live from the configs instead of loading |
| `--variant LABEL=CFG[,CFG]` | a setting quantized live from the base configs plus these extra YAMLs. Repeatable; the way to compare two configurations rather than two saved checkpoints |
| `--sample N` | calibration sample index. Repeatable; defaults to `0`. Every setting is measured on every sample |
| `--output PATH` | the page; default `reports/fakequant-probe.html`. `<output>.measurements.json` is always written beside it |
| `--redraw MEASUREMENTS.json` | draw the page from a previous run's measurements and probe nothing. No model, no GPU, no configs |
| `--resume-dir DIR` | keep each block as it is calibrated and pick up from it after an interruption; one subdirectory per setting, because their finished blocks are not interchangeable |
| `--detail N` | how many of the worst modules per combination carry the per-channel figures (default 24). Every module carries its scalars regardless |
| `--detail-match REGEX` | modules matching this carry figures whatever they rank; what is worst and what an experiment is about are rarely the same modules |
| `--bins N` | how many bins each value/error distribution is summarised into (default 48). The distributions are computed but the current page and measurements file carry the four scalars only, so this changes nothing visible today |
| `--dump-match REGEX`, `--dump-dir DIR` | save the raw tensors of matching modules -- stored weight, original weight, branch, raw input, smoothed input -- one `.pt` per module, for offline what-if experiments. Written by rank 0 only |

Live settings (`--variant`, or `--checkpoint LABEL=`) reuse whatever the shared cache holds for
that configuration and compute the rest; the probe opens the cache read-only and never publishes
into it, so a probe run cannot leave behind a cache entry a later quantization run would trust.

Every run writes two files: the page, and `<output>.measurements.json` with every combination in
full. The page is drawn from a thinned copy of that file; the file is what `--redraw` reads.

## 3. Reading the page

The page is one self-contained file: inline script, inline styles, calibration thumbnails as data
URIs. It survives being copied off the machine that made it. It follows the viewer's colour scheme
(`color-scheme: light dark`, and honours `data-theme="dark"`/`"light"` on the root element).

Top to bottom (the DS7 INT4 page, `reports/ds7-int4-ab-probe.html`, checkpoint `int4`):

![The top of the page: chooser, summary strip, the note naming the unhooked modules, the hook inventory](images/probe/probe-overview.png)

**Chooser.** Three dropdowns and a thumbnail: *fake-quantized weights* (which setting), *calibration
sample*, and *compare against* (a second setting, or "— nothing —"). Everything below re-renders
from data already in the page when a dropdown changes; nothing is fetched. A combination that was
not probed simply cannot be selected.

**Summary strip.** Five cards: modules probed; modules without a quantizing hook (red when nonzero,
followed by a note naming them -- these run in full precision); median output error; 99th
percentile; worst module. The quantiles run over every probed module, unquantized ones included:
on a recipe that leaves a whole tier in bf16 -- the DS7 Nunchaku-aligned recipe probes 294 modules
and quantizes 128 -- the median card reads `0.000%`, and the number to read is the 99th percentile
and the worst module, or the median over the quantized modules from the table.

**What is attached.** The hook inventory (how many modules carry each hook kind) and the coverage
tally (how many modules have 0, 1, 2, ... quantizing hooks). This is where a rotated checkpoint
shows `input rotation: 16` and an unrotated one does not.

**Where the error is.** Every module's output error as one bar, worst first (red). With a second
setting selected its bars are drawn behind in orange, against a *shared* ceiling: normalising each
to its own worst module would make every setting look identically shaped and hide the comparison.

![The error profile of int4 (red) with int4rot behind it (orange): the tallest bars are the ones that came down](images/probe/probe-profile.png)

**The worst N modules.** One card per module carrying figures (`--detail` worst, plus
`--detail-match`). Each card has the module name, type, shape, key, hook counts, then the hook list
as pills in the order the hooks fire (`activation smoother · pre`, `input rotation · pre`,
`low-rank branch · pre+post`, `input quantizer · pre`; an inactive hook is struck through), then a
row per comparison with rel L2, SNR, cosine, max err, and for the weight and input rows a
per-channel figure. In the figure, **blue** is the per-channel max magnitude before the step the row
is about -- the raw input before smoothing, the original weight before the low-rank split -- and
**green** is what the quantizer was actually given; a **red tick** on the axis marks a channel that
mostly rounded to zero, and the note above the table names it with how much of the tensor's energy
it carried. The step's job is a flat green curve, so the figure shows it working or not.

**Every module.** The full table, ordered worst output error first: module name, `quantized by`
(count of active quantizing hooks, `+w` when the weight was replaced in place; red `0` when
neither), weight, input, output error, and with a comparison selected `output (b)` and the ratio
`a/b`.

![The table with a comparison selected, filtered here to the sixteen ff.net.2 rows: output (b) and the ratio a/b appear as two extra columns](images/probe/probe-table.png) There is no interactive sort; the order is the output error, which is the one that matters.
Clicking a row pins that module's card below the table -- with figures if it has them, scalars only
otherwise, and a note saying which. Sorting by another column, or filtering by name, is a job for
the measurements file (§4).

**The run.** The metadata: model, calibration path, the settings and their paths, the samples, and
how long the probe took.

An **unhooked** module -- one at the bf16 tier, with no quantizing hook and its weight not replaced
-- appears in the table with all three errors at `0.000%` and no card and no blue line: the page
draws figures only for modules that were quantized, because the card would be two identical curves
and a row of zeros. It is counted in the "without a quantizing hook" card, which is a warning when
the recipe meant to quantize it and expected when the recipe put it at bf16 on purpose. On the DS7
recipe the 166 such modules (`conv_in`, `conv_out`, `proj_in`/`proj_out`, the time embedding, the
cross-attention key/value projections, ...) are the recipe's Nunchaku-aligned skips, not a bug.

## 4. Comparing checkpoints

Two settings that share configs go in one call, and the *compare against* dropdown puts one beside
the other:

```bash
python -m tools.diffusion.probe_fakequant <same configs> \
    --checkpoint int4=runs/ds7/int4-s128-nk-model \
    --checkpoint gptq-off=runs/ds7/int4-s128-nk-rtn-model \
    --sample 0 --output reports/ds7-int4-a-vs-b.html
```

Two settings that need *different* configs cannot: the probe rebuilds every checkpoint through
`ptq()` under the configs it was given, and `ptq()` refuses a checkpoint whose configs disagree with
it (§6). The DS7 rotation A/B is the standard case -- `int4-s128-nk-model` was written without
`svdquant/rotate-g64.yaml` and `int4-s128-rot64-model` with it. Run the probe twice, once per config
set, then merge the two measurements files and redraw:

```bash
python -m tools.diffusion.probe_fakequant <configs> runs/ds7/int4-s128-nk.yaml \
    --checkpoint int4=runs/ds7/int4-s128-nk-model --sample 0 \
    --output reports/ds7-int4-nk-probe.html
python -m tools.diffusion.probe_fakequant <configs> examples/diffusion/configs/svdquant/rotate-g64.yaml \
    runs/ds7/int4-s128-rot64.yaml \
    --checkpoint int4rot=runs/ds7/int4-s128-rot64-model --sample 0 \
    --output reports/ds7-int4-rot64-probe.html
```

```python
import json
a = json.load(open("reports/ds7-int4-nk-probe.measurements.json"))
b = json.load(open("reports/ds7-int4-rot64-probe.measurements.json"))
a["checkpoints"] += b["checkpoints"]      # the dropdown entries, in order
a["pairs"].update(b["pairs"])             # {checkpoint id: {sample id: records}}
json.dump(a, open("reports/ds7-int4-ab.measurements.json", "w"), separators=(",", ":"))
```

```bash
python -m tools.diffusion.probe_fakequant --redraw reports/ds7-int4-ab.measurements.json \
    --output reports/ds7-int4-ab-probe.html --detail-match 'ff\.net\.2'
```

The payload is `{"metadata", "checkpoints": [{id, label, path}], "samples": [{id, label, ...}],
"pairs": {checkpoint id: {sample id: {summary, modules}}}}` (`build_payload` in `probe_report.py`).
Checkpoint ids must differ across the two runs (`int4` and `int4rot` above), and the sample ids must
agree for the comparison dropdown to line them up. `--redraw` takes seconds, needs no configs, no
GPU and no model, and is also how `--detail`/`--detail-match` are changed after the fact: every
measurements file holds every module's figures, and the page carries only the ones it draws.

## 5. Reading a result: the DS7 INT4 rotation A/B

DreamShaper 7, W4A4 INT4 g64 SVDQuant+GPTQ, 128 calibration samples, Nunchaku-aligned recipe;
A = `runs/ds7/int4-s128-nk-model`, B = `runs/ds7/int4-s128-rot64-model` (block Hadamard G=64 on
`ffn_down_proj`, `docs/rotation_stage.md`), both loaded the same `smooth.pt`. Probed on calibration
sample 0. Pages: `reports/ds7-int4-nk-probe.html`, `reports/ds7-int4-rot64-probe.html`, merged
`reports/ds7-int4-ab-probe.html`.

Open A's page. The worst-module card reads 18.13%; the table's first row is
`up_blocks.3.attentions.0.transformer_blocks.0.ff.net.2`, `Linear`, `320×1280`, key
`up_ffn_down_proj`, hooks `activation smoother`, `low-rank branch`, `input quantizer`. Its rows:

| | rel L2 |
| --- | --- |
| weight | 9.58% |
| input | 16.36% |
| output | 18.13% |

![The pinned card of up_blocks.3.attentions.0.transformer_blocks.0.ff.net.2 on int4: three hooks, eight input channels that mostly rounded to zero, and a spiky blue input profile that smoothing (green) flattened but did not tame](images/probe/probe-card-base.png)

The input side carries the error, not the weight side, and the input figure shows why: the green
curve (after smoothing) is flatter than the blue one but still spiky, and the input is a GEGLU
output -- `h * gelu(g)`, heavy-tailed by construction (`docs/rotation_demo.md` measured its kurtosis
at 25.9). Smoothing has done what a per-channel scale can do; what is left is 4-bit resolution on
a heavy tail. That is the hypothesis a rotation at the quantization boundary exists to test.
Scrolling the table, all sixteen `*.ff.net.2` modules sit near the top with the same shape -- input
error well above weight error -- so it is a property of the role, not of one block.

Open B's page, or the merged page with A selected and B in *compare against*. Three things confirm
the fix rather than a coincidence:

1. **The hook list changed where it should.** The `ff.net.2` cards now read `activation smoother`,
   `input rotation` (`block Hadamard G=64`), `low-rank branch`, `input quantizer`, in that order, and
   the inventory shows `input rotation: 16`. No other module gained a hook.

   ![The same module on int4rot: a fourth pill, input rotation · pre · block Hadamard G=64, sits between the smoother and the branch; the input row's green curve is now flat and the rounded-to-zero note is gone](images/probe/probe-card.png)

   The card also shows *why* the number moved: the input row's blue curve is the input the module
   receives -- unchanged, still spiky -- and the green curve is what the quantizer was given, which
   after the rotation is flat, and the eight "rounded to zero" channels the A card lists are gone.
   That is the rotation doing what smoothing could not: a per-channel scale can equalise channels,
   only a mixing transform can take the tail out of each one.
2. **The input error halved on the target, and the output followed.** The 16 rotated modules:

   | | weight err | input err | output err |
   | --- | --- | --- | --- |
   | A median over 16 | 11.39% | 17.70% | 14.17% |
   | B median over 16 | 10.14% | 9.71% | 8.05% |
   | worst module, A → B | 9.58 → 8.85% | 16.36 → 10.15% | 18.13 → 12.13% |

   All 16 improved on all three columns. The weight column moves too, a little: the reference is
   `W M` and GPTQ quantized it against `MᵀHM`, so the weight side sees the rotated basis as well.
3. **Nothing else moved.** Model-wide, the median output error over the 128 quantized modules went
   7.71% → 7.47% and the worst module 18.13% → 13.27% (now a different module); the 112 non-target
   modules moved −0.006 points on average, i.e. only by the different replayed inputs they see
   downstream. In the merged page the `ratio` column is `~1.00×` everywhere except the sixteen
   `ff.net.2` rows.

Had (1) shown the hook without (2), the fold and the hook would be inconsistent; had (2) come with
a large move in (3), the change would be somewhere other than where the recipe put it. The
warm/cold check on the same checkpoint (`docs/rotation_stage.md` §6) is the last leg: the numbers
came through `rotate.pt` and the runtime applier, not through in-process state.

## 6. Pitfalls

- **The weight reference is the smoothed and rotated weight, not the checkpoint's.** `ptq()` fills
  `probe_weights` after smoothing and after the block rotation
  (`collect_activation_orig_weights`, `docs/architecture.md` §2 step 6), because both are exact
  transforms and the weight quantizer's error is its distance from the weight it actually quantized.
  Measured against the shipped weight, every smoothed module would carry the smoothing scale as
  "error" and the modules with the largest scales would look the most broken. The consequence: the
  weight column says nothing about smoothing or rotation themselves -- those are exact -- only about
  what the quantizer did afterwards.
- **One sample, one step.** The probe runs one calibration sample at batch size one, at the
  timestep that sample was captured at (`#0 0421-0 @ step 15` in the DS7 pages). Different samples
  and steps exercise different ranges; the page says which one it used, and `--sample` is repeatable
  for a reason. A number that matters should be checked on a second sample before it decides
  anything.
- **The configs must match the checkpoint.** `ptq()` refuses a `model.pt` whose `rotate.pt`
  presence disagrees with `quant.wgts.rotation` -- a rotated checkpoint holds `W M` and is a
  different function without its hooks; an unrotated one with hooks installed is wrong the other
  way -- and the smoothing and branch loaders have their own guards (`_check_fuse_setting`,
  `_assert_branches_are_covered`). "Refused" is the good outcome; a config that is merely
  *different* (a skip list, a group size) rebuilds a different model against the same weights and
  the probe cannot tell. When in doubt, use the run's own YAML, as the examples above do.
- **The measurement is local.** A module's output error is its own contribution on a fixed input.
  Two modules at 8% do not add to 16% downstream, and a module at 2% that feeds a sensitive
  consumer may matter more than one at 12% that does not. The probe ranks culprits; it does not
  predict images.
- **Numbers depend on the reference forward being the module's real arithmetic.** A hook the probe
  does not know is reported by its class name and treated as non-quantizing (kept running under
  the reference). A new kind of quantizing hook needs a case in `_describe_hook`, or its effect
  will be silently counted as part of the module.
