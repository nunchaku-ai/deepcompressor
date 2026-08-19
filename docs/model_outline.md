# The outline viewer

`tools/diffusion/model_outline.py` builds a denoiser, traces it once as it ships and once as the
calibrator will see it, and writes down every module of both -- its class, its shapes, and, for
every module a quantization key reaches, what the configuration will do to it and what it shares a
scale with. `tools/graph_viewer/outline.html` draws that as one page: a tree per block, a dataflow
graph per block, and a detail pane per module. It is the tool that answers "did I write this
plugin's quantization configuration correctly?" before a single calibration sample is spent, and it
is the counterpart of the fake-quant probe (`docs/probe_fakequant.md`), which answers "what did
quantization cost?" afterwards.

The CLI is `tools/diffusion/model_outline.py`; the page is `tools/graph_viewer/outline.html`;
`tools/graph_viewer/bundle_outline.py` folds a payload into the page so it opens from disk. The
annotations both the outline and the Netron export (`docs/graph_export.md`) read come from
`deepcompressor/graph/annotate.py` (`transform_provenance`, `quantization_facts`), so the two views
cannot disagree about what shares a scale. This document is about using the viewer; the module
docstrings say why it is shaped the way it is.

## 1. What it answers

Two questions, both asked before any quantization runs:

- **Did I write this plugin's quantization configuration correctly?** A plugin
  (`docs/adding_a_new_model.md`) declares how the framework should read a model: which modules
  are the key modules, which of them share an input, how attention is laid out. Get it wrong and
  the run does not fail -- it quantizes the wrong thing, or the right thing on the wrong scale, and
  the mistake surfaces as a bad number after hours of calibration. The outline renders what the
  framework *understood*: every module, which ones it will quantize, under which key and tier, and
  which ones are forced onto one scale because they read one tensor. A layout declared wrong shows
  up as a projection in the wrong group, or a weighted module with no key, in seconds.
- **What does the calibrator see after the transforms?** The graph transforms (`fuse_qkv`,
  `split_output`, `split_input`, `shift_unsigned`; `docs/graph_export.md`) or the plugin's own
  patch functions rewrite the model before calibration. The outline traces the model both before and
  after, and marks what the rewrite added, removed and retyped, so `attn.to_qkv_mlp_proj.linears.3`
  is visibly this framework's doing and not something the model ships.

What it does **not** answer: numbers. Nothing here is measured -- no weight error, no activation
range, no output drift. The "Distributions" panel in the detail pane is a placeholder (section 6).
For "which modules does this recipe hurt", quantize and run the probe (`docs/probe_fakequant.md`).
For the edges themselves -- what feeds what, where a transform moved a boundary, at operator
resolution and in Netron -- use the exporter (`docs/graph_export.md`).

## 2. Running it

Two commands. The first builds the model, traces it, and writes the outline; the second turns the
outline's JSON payload into a page that opens from disk. From the README's "Visual diagnostics":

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

The positional configs are the model YAML and the quantization YAMLs, layered the same way a PTQ
run layers them, and the quantization YAMLs matter: the tiers on the page are resolved from
`config.quant` (its `recipe` and its `layers` rules) exactly as `DiffusionQuantConfig.organize`
resolves them for a run, so a configuration that turns the modulation down to bf16 shows bf16, and
a configuration you did not pass shows the built-in role table instead.

| Option | Meaning |
| --- | --- |
| `configs` | positional; the diffusion model YAML plus quantization YAMLs. Omit them entirely and the tool builds a tiny random `Flux2Transformer2DModel` stand-in with no spec and no quant config -- a smoke test of the tool, not of a model |
| `--spec PATH` | graph spec YAML. Defaults to `configs/graph/<model>.graph.yaml`; if that file does not exist the tool prints a note and falls back to the plugin's own patch functions (section 6). A path given explicitly must exist |
| `--sample PATH` | the calibration `.pt` sample to trace with. Defaults to the sample the spec names, else the first sample of the configured calibration set (`calib.get_sample_path()`), so the calibration data must have been prepared |
| `--device DEV` | default `cuda`. `cpu` works and gives the same outline; the model is built in full on whichever you name |
| `--output PATH` | write the Markdown outline here instead of printing it to stdout |
| `--json PATH` | also write the viewer payload here. Put it under `tools/graph_viewer/data/<name>.json` for `bundle_outline` to find it |
| `--expand-all` | in the Markdown, list every block in full instead of the first block of each family plus one line per repeat |

`bundle_outline` takes the payload *name* (the file under `tools/graph_viewer/data/` without
`.json`), and `-o/--output` (default `tools/graph_viewer/data/<name>.outline.html`). Run it with no
name to list the payloads present.

Three files, three purposes:

- **The `.md` outline** (`--output`) is the model at the level the PTQ log names things: one line
  per module -- `name -- Linear 3072→3072 (no bias) · 1×4608×3072 → 1×4608×3072 · key
  ffn_up_proj · w4a4 · carved out of to_qkv_mlp_proj · one smoothing scale over 4` -- with the
  modules outside the blocks first, then one block per family expanded and the rest folded to
  "identical in shape to", then "What the replace changed": how many modules changed class,
  disappeared, appeared, folded so `up_blocks.*.resnets.*.conv1 ×12` stands for all twelve. It is
  what you paste into a review or diff between two plugin versions.
- **The `.json` payload** (`--json`) is what the page draws: the before and after tree of every
  block, the before and after dataflow of every block at two levels, and the same change summary.
  `outline.html` fetches `data/<name>.json` relative to itself (`?model=<name>` picks which), so
  opened straight from disk the fetch is blocked and the page shows an error. It works from any
  static server rooted at `tools/graph_viewer/` -- `python -m http.server` there is enough.
  `tools/graph_viewer/server.py` is a different thing: the shell that embeds Netron for the
  exporter's `.onnx` views, and it needs an export directory with an `index.json`.
- **The bundled `.html`** is `outline.html` with the payload substituted for the fetch. One
  self-contained file, a megabyte or two, opens from disk, survives being mailed. It exists because
  "is this new plugin's structure right?" is a question you ask someone else.

Cost: the tool builds the pipeline with `config.pipeline.build(device=..., apply_patches=False)` --
the full model, real weights -- loads one calibration sample, and runs two forward passes on it
(before and after the transforms) under the tracing probe. Loading the weights dominates; the two
forwards are cheap on a GPU and slow but identical in outcome on CPU. No calibration, no
quantization, no cache is read or written.

## 3. Reading the page

The page follows the outline of the model rather than a table: a nav down the left, the block in
the middle, the selected module on the right. Everything below re-renders from data already in the
page; nothing is fetched after load. Top to bottom, on the FLUX.2 Klein page
(`reports/klein-outline.html`, `single_transformer_blocks.0` selected):

![Tree mode, After replace, single_transformer_blocks.0, row attn.to_qkv_mlp_proj.linears.3 selected: the SplitOutputLinear with four w4a4 linears, each ⊘ of to_qkv_mlp_proj and ⇠ 4 on one scale, and the detail pane](images/outline/outline-tree.png)

**Header.** The model class (`Flux2Transformer2DModel`) and its block families with counts
(`transformer_blocks ×5 single_transformer_blocks ×20`). Then the controls:

- **Tree / Graph** -- the two modes. Tree lists modules; Graph draws dataflow. Switching modes
  clears the selection.
- **After replace / Before / Compare** -- which stage. *After replace* is the model the calibrator
  sees, and the only stage that carries quant keys and tiers, because keys are resolved against the
  transformed model. *Before* is the model as it ships, carrying provenance only. *Compare* draws
  both side by side.
- **Structure / All ops** and **Show shapes** -- Graph-mode controls, described with the graph
  below.
- **filter modules…** -- Tree mode only; a substring matched against a module's path, description
  and class. A row is kept if it matches or if a descendant does, so the ancestors of a match stay
  visible.
- **Hide detail / Show detail** -- collapses the right-hand pane so a wide graph gets the room.
- **Legend**, right-aligned. In Tree mode: `⊕ fused`, `⊘ carved`, `⇠ one scale`, and the three
  tier badges `w4a4` `w4a16` `bf16`. In Graph mode the badges give way to a border key (below);
  showing both at once would say the same three colours mean two things.

**The `#unkeyed` notice.** Between the header and the workspace, and usually empty. When any
weighted module the trace saw called (`Linear`, `Conv*`) has no quantization key, a red box says
so once, in words: how many, how many parameters they hold, that they keep their full-precision
weights with no setting calibrated and no hook attached and nothing else on the page or in the run
log saying so; then the list, largest first, each with what produced its input, and the keys the
model does use. It is said once at the top rather than marked on every row because a module no key
reaches is a fact about the configuration, not about that line of the tree. Two cases hide in the
list. A projection deliberately left in full precision -- the first and last projections usually
are -- and a module fed a constant (`new_zeros`, `zeros_like`, ...), which computes nothing and is
flagged `[computes on a constant -- dead weight, not a missing setting]`; quantizing it would
calibrate a search against zeros.

**Nav.** One entry per view: `Outside the blocks` under `model`, then one group per block family
with its count -- `transformer_blocks (5)`, `single_transformer_blocks (20)`; for a UNet
`down_blocks (4)`, `mid_block (1)`, `up_blocks (4)`. A family of one, like `mid_block`, has no
index. `Outside the blocks` shows the embeddings, norms and projections that are not inside any
block; in Graph mode each block is one node there, and a run of identical blocks folds into a
single `family ×N` node so the top view shows the trunk and not twenty copies.

**Tree rows.** Under a block head (`Flux2SingleTransformerBlock · in 1×4608×3072 , 1×9216 ,
4608×128 , 4608×128 · out 1×4608×3072`) one row per module, indented by containment, with a twisty
to collapse a subtree. Left to right: the module name; its class or a one-line description
(`Linear 3072→18432 (no bias)`, `Conv2d 320→320 k1`, `Embedding …`) -- purple when the module
carries a weight, dimmed otherwise, because only a weight-bearing layer is a thing a scale can
attach to; the shapes it read and wrote on its first call, in green (`1×4608×3072 → 1×4608×18432`);
then, if a key reaches it:

- a **tier badge**, `w4a4` (red), `w4a16` (orange) or `bf16` (cyan). bf16 has a colour of its
  own so that "deliberately kept in high precision" is not the same grey as "not a thing a scale
  attaches to". No badge on a weighted, called module means no key reached it -- and that is what
  the `#unkeyed` notice is for;
- an **origin mark**, orange: `⊕ N fused` on a module that absorbed N projections, `⊕ into
  <target>` on a projection about to be folded away, `⊘ of <source>` on a sub-Linear carved out
  of a bigger one. Hover for the transform kind and its consequence in a sentence. Warm colour
  because it is a deepcompressor artifact and not the model's own;
- a **share mark**, `⇠ N on one scale`: this module reads the same tensor as N−1 others, so one
  smoothing scale and one input quantizer serve all N. Hover lists them. It appears only when the
  input group is *larger* than the weight group drawn in the detail pane; three projections that
  are quantized as one weight and also read one tensor carry no `⇠`, because that would be the same
  set of modules under a second name (section 4).

In *After replace* and *Compare*, a coloured left border marks what the replace did to the row:
green for **added** (the path did not exist before), orange for **retyped** (same path, different
class -- `Linear` → `SplitOutputLinear`), red and dimmed for **removed** (the path is gone after;
visible in the Before column of *Compare*). These come from comparing the two trees, so they are
present even for a model with no spec.

**Detail pane.** Click a row (or a graph node) and the pane on the right fills in. The fields, in
order, each shown only when it has a value:

| Field | Meaning |
| --- | --- |
| `path` | the full dotted module path |
| `class` | the Python class |
| `shape in`, `shape out` | the tensors read and written on the first call |
| `called` | `yes`; `container` for a bare `ModuleList`/`ModuleDict`, which has no forward; `no` for a module the trace never saw run |
| `quant key` | the key `named_key_modules()` gives it -- `ffn_up_proj`, `attn_qkv_proj`, `up_ffn_down_proj`. This is the name a `layers:` rule matches |
| `tier` | `w4a4` / `w4a16` / `bf16`, as `expand_layer_overrides` resolves it from the built-in role table plus the configuration's `layers` rules |
| `applies` | which of `weights, inputs, outputs, smooth, low-rank, gptq` the tier decision enables |
| `transform` | the spec transform kind that touched this path -- `split_output`, `fuse_qkv`, `split_input`, `shift_unsigned` |
| `consequence` | what it does to a scale, in one sentence: "4 projections read one input tensor, so one smoothing scale serves them all" |
| `fused from` / `fused into` / `carved out of` | the other half of the transform: the sources a target absorbed, the target a source folds into, the Linear a sub-Linear was cut from |
| `one weight scale, N modules` / `weight scale: this module alone` | the projection group (`iter_projection_groups`): quantized as one weight, sharing one low-rank branch |
| `one input scale, N modules` | the input group (`unite_shared_inputs`) when it is larger than the weight group: reading one tensor, so one input quantizer and one smoothing scale |
| `replace` | `added` / `retyped` / `removed`, when the row carries a border |

Below that, **Distributions**: a dashed placeholder reading "Weight and activation histograms will
render here once the calibration artifacts are wired in" for a keyed module, or "This module
carries no quantized weights" otherwise. Nothing is drawn there yet (section 6).

In the screenshot, `attn.to_qkv_mlp_proj.linears.3` reads: class `Linear`, `1×4608×3072 →
1×4608×18432`, called yes, quant key `ffn_up_proj`, tier `w4a4`, applies weights, inputs, outputs,
smooth, low-rank, gptq, transform `split_output`, consequence "4 projections read one input tensor,
so one smoothing scale serves them all", carved out of `attn.to_qkv_mlp_proj`, weight scale "this
module alone" -- and its row carries `⇠ 4 on one scale`. That is the whole story of the single
block in one pane: the FFN up-projection is its own weight, its own key, and yet on the same
smoothing scale as q, k, v. Click `linears.0` and the same pane says `attn_qkv_proj`, "one weight
scale, 3 modules", "one input scale, 4 modules".

**Compare.**

![Compare, same block: Before (one to_qkv_mlp_proj Linear 3072→27648, one to_out Linear 12288→3072) beside After (SplitOutputLinear with four linears, ConcatLinear with two)](images/outline/outline-compare.png)

Before on the left, After on the right, same block. Before: `to_qkv_mlp_proj` is one `Linear
3072→27648 (no bias)` and `to_out` one `Linear 12288→3072`. After: `to_qkv_mlp_proj` is a
`SplitOutputLinear` holding `linears.0..3` (three `3072→3072`, one `3072→18432`) and `to_out` a
`ConcatLinear` holding `linears.0` (`3072→3072`) and `linears.1` (`9216→3072`). The orange border on
the two parents on both sides says retyped; the green border on the sub-Linears says added. Read
the pair, not either half: in After the four look like something the model ships; in Before the
one Linear gives no hint that it is about to be quantized as three-plus-one (section 5).

**Graph.**

![Graph, Structure level, After replace, detail hidden: in[0..3], norm/chunk/add/mul+add, the dotted box "4 read one tensor → one input & smoothing scale" around the four linears with an inner box "3 quantized as one weight (replace)", then cat/split, gate_fn SiLU, norm_q/norm_k, attention, split into to_out.linears.0/1, add, mul+add](images/outline/outline-graph.png)

The block's dataflow, top to bottom, laid out by longest path. Nodes are of four kinds: the block's
**inputs** and **outputs** (`in[0]`..`in[3]`, blue border); **modules** that are leaves of the tree
(no children of their own) -- a purple fill when the module carries a weight (`linear/conv` in the
legend), a neutral one otherwise (`norm LayerNorm`, `attn.norm_q RMSNorm`, `attn.mlp_act_fn.gate_fn
SiLU`); and **operators** that ran *between* modules (rounded pills: `chunk`, `add`, `mul+add`,
`cat`, `split`, `unbind`, `mul`, `attention`). An operator inside a leaf module -- the `F.linear`
inside a `Linear` -- is not drawn, because the module's node already stands for it. Reshapes,
`contiguous`, `.to()`, and their kin are dissolved into the edge they sit on. A `mul` feeding one
`add` is drawn as one `mul+add`, because both the modulation `norm(x)·(1+scale)+shift` and the gated
residual `x + gate·y` have that shape and the graph alone cannot tell them apart. Hover a node and
its edges light up; click it and the detail pane shows the module (or, for an operator, its kind and
op name).

Three orthogonal channels on a node, so none has to share a colour with another:

- the **fill** says what kind of thing it is (weighted layer / other module / op / port);
- the **border colour** says which tier quantizes it -- red `w4a4`, orange `w4a16`, cyan `bf16`,
  grey `no tier`. A purple box with a grey border is the one thing to look for: a weight layer no
  rule decided on;
- the **border dash** says what the replace did to it -- `dashed = replaced` in the legend; added,
  retyped and removed each have their own dash. In the screenshot the four `to_qkv_mlp_proj.linears`
  and the two `to_out.linears` are dashed red: added by the replace, tier w4a4. An origin glyph
  (`⊕`/`⊘`) sits in the node's top-left corner.

Two kinds of dotted **group boxes** enclose members of a scale group, which the layout keeps
adjacent for the purpose:

- the outer, orange, `⊡ N read one tensor → one input & smoothing scale` -- the input group;
- the inner, in the tier's colour, `⊟ <anchor> · N quantized as one weight` -- the weight group,
  with `(replace)` appended when its members exist because a transform put them there.

The outer box is only drawn when it holds more than the inner one already does; a group that is
one weight *and* one input gets the inner box alone. In the screenshot: one outer box around all
four `to_qkv_mlp_proj.linears`, and inside it one inner box `attn.to_qkv_mlp_proj.linears.0 · 3
quantized as one weight (replace)` around `linears.0..2`; `linears.3` sits in the outer box only.
Downstream, `cat` re-joins the four parts and `split` takes them apart again -- the split is drawn,
never dissolved, because folding a multi-output op away would union its outputs and every consumer
would appear to read the whole tensor (`tests/test_model_outline_flow.py` holds that line, and that
every non-input tensor in the flow has a producer). Then `gate_fn SiLU`, `norm_q`/`norm_k`,
`attention`, `cat`, a `split` into `to_out.linears.0` (`3072→3072`, the attention half) and
`to_out.linears.1` (`9216→3072`, the feed-forward half), `add`, and the gated `mul+add` residual.

**Structure / All ops.**

![Graph, All ops level: every operator, including the __getitem__ slices and the separate mul and add of each modulation](images/outline/outline-graph-ops.png)

*Structure* is the default and drops what picks apart or re-packs a tensor without mixing two
sources -- `__getitem__`, `select`, `unbind`, `stack`, `neg`, `chunk`, `split`, `cos`, `sin`,
`sqrt`, `pow`, `repeat_interleave` -- but only when the op has a single output; a `chunk` or `split`
with several outputs stays (which is why they still appear in the Structure view above). That takes
the rotary-embedding arithmetic out of the picture and leaves the wiring. *All ops* keeps every
operator that ran between modules, and does not fuse `mul`+`add`; it is the level for checking
that a modulation really is `chunk → __getitem__ → add → mul → add`, and it is the noisier one.
**Show shapes** prints each produced tensor's shape once, under its producer, in either level.

**A UNet.**

![DreamShaper 7, Tree, up_blocks.3 selected, ...transformer_blocks.0.ff.net.2 selected: proj_in and proj_out Conv2d bf16, self-attention and feed-forward Linears w4a4, cross-attention key/value bf16, detail pane with quant key up_ffn_down_proj](images/outline/outline-ds7.png)

The same page for `UNet2DConditionModel` (`sd1.5-dreamshaper-7`, the recipe from
`docs/rotation_stage.md`): families `down_blocks (4)`, `mid_block (1)`, `up_blocks (4)`; under
`up_blocks.3` the `attentions` list, each `Transformer2DModel` with `norm GroupNorm`, `proj_in
Conv2d 320→320 k1` badged `bf16`, then `transformer_blocks.0` with `attn1` (`to_q`, `to_k`, `to_v`
`Linear 320→320` w4a4, `to_out.0` w4a4, `to_out.1 Dropout` unbadged, no weight), `attn2` (`to_q`
w4a4; `to_k`, `to_v` `Linear 768→320` reading the `1×77×768` text tensor badged `bf16` -- the
recipe's `role:attn_add` rule, because Nunchaku's SDXL engine keeps the cross-attention key and
value in full precision), `ff.net.0 GEGLU` with its `proj
320→2560` and `ff.net.2 Linear 1280→320`, and `proj_out Conv2d` `bf16`. The detail pane for
`ff.net.2`: key `up_ffn_down_proj`, tier `w4a4`, all six techniques, weight scale this module alone.
No `⊕`/`⊘` marks anywhere and no `transform` row: DS7 has no graph spec (section 6). `to_q`, `to_k`,
`to_v` carry no `⇠` mark although they read one tensor -- click one and the pane says "one weight
scale, 3 modules": they are one weight group *and* one input group, so the input group is not said
twice.

**What a wrong plugin looks like.** The page is a picture of what the framework understood, so a
misdeclared plugin (`docs/adding_a_new_model.md`) is visible as a shape rather than as a number:

- **A projection with no badge.** A weighted, called module with no tier badge (tree) or a purple
  box with a grey border (graph) is a module no key reached: `named_key_modules()` did not yield it,
  or `expand_layer_overrides` found no rule for its key. The `#unkeyed` notice names every such
  module at the top. If the key exists but no rule names it, the run logs `N key(s) match no layer
  rule and will be quantized on every axis by default` (`deepcompressor/app/diffusion/quant/
  layers.py`) -- the least safe default, aimed at the plugin author who read the role table, saw
  their role was not in it, and concluded nothing would touch it. Either add the module to the
  struct, or add a `layers:` rule naming its key with the tier it should have.
- **A group that should share a scale but does not.** Two projections that read one tensor should
  carry the same `⇠ N` count and sit in one outer box in the graph. If one says `⇠ 3` and its
  neighbour says nothing, or two boxes are drawn where the model has one tensor, the struct's
  `input_group_id` / `merge_input_group` answers do not match the wiring the graph shows -- and the
  graph shows the wiring, so the two can be checked against each other on the same screen. Smoothing
  would then fit two scales to one tensor and apply the wrong one to half of it.
- **A fused module that should have been split, or the reverse.** In *Compare*, a `Linear` that the
  model ships fused (a `to_qkv_mlp_proj`, a `qkv`) and that is still one `Linear` on the After side,
  with one badge and no `⊘` marks under it, will be quantized as one weight on one key -- q, k, v
  and the FFN up-projection all as `attn_qkv_proj`. Either the spec is missing its `split_output`
  transform, or the plugin does not declare the fused projection to
  `replace_fused_linear_with_concat_linear`. The change summary at the end of the `.md` (`N modules
  changed class, N paths disappeared, N appeared`) is the count to compare against what the spec
  should have done.
- **A module marked `called: no`.** The trace never saw it run on the calibration sample -- the row
  has no shapes, the `.md` says `*not called*`. Either the sample does not exercise that path (a
  guidance embedder on a model run without guidance), or the module is dead. A dead module that a
  key does reach would still be quantized, calibrated against inputs it never sees; one fed a
  constant is called out in the `#unkeyed` notice as dead weight.

## 4. Scale groups: one weight versus one input

Two different kinds of sharing, and the page keeps them apart because the calibration passes do
(`deepcompressor/app/diffusion/nn/grouping.py`):

- A **weight group** (`iter_projection_groups`) is a set of key modules quantized as one weight:
  one weight scale, one shared low-rank branch fitted across all of them, one GPTQ pass. It is what
  the detail pane calls `one weight scale, N modules` and the graph's inner `⊟` box.
- An **input group** (`unite_shared_inputs`) is every module reading one tensor, across weight
  groups: one cache entry, one input quantizer, one smoothing scale. It is `one input scale, N
  modules`, the tree's `⇠ N on one scale`, and the graph's outer `⊡` box.

They are separate fields because they are separate sets, and the FLUX.2 Klein single block is the
case that forces it: `to_qkv_mlp_proj` splits four ways; q, k, v are one weight group under
`attn_qkv_proj` while the feed-forward up-projection is its own under `ffn_up_proj` -- a different
key, its own weight scale, its own branch -- and yet all four read one tensor and are therefore on
one smoothing scale. A single "scale group" field would have to claim three members or four and be
wrong either way. `docs/graph_export.md` "Node attributes" makes the same argument for the
exporter's `weight_group` / `input_group` attributes; they are the very same annotations.

The page draws the input group only where it says something the weight group does not: when it is
strictly larger. That is why q/k/v of a plain attention (DS7 above) carry no `⇠` and only an inner
box, and why the four Klein sub-Linears carry `⇠ 4` with an inner box of three.

## 5. Before and after, and why both are drawn

The transforms decide what a scale group *can* be. Before `split_output`, `to_qkv_mlp_proj` is one
Linear and can only be one weight on one key; after it, it is four Linears that can be grouped
three-plus-one. Before `split_input`, `to_out` reads one `12288`-wide tensor and gets one input
scale; after it, `ConcatLinear` gives the attention half and the feed-forward half a scale each.
Read *After* alone and `linears.3` looks like something the model ships; read *Before* alone and
nothing says the one Linear is about to be quantized as a unit of three plus a unit of one. So the
page traces both, and each side is told the other half through the provenance fields
(`carved out of` on the After side, the `⊕ into` mark on the Before side), and *Compare* puts them
side by side. `docs/graph_export.md` "Reading the pair" is the longer version, with the table of
what each transform kind does to a scale.

## 6. Limits

- **The Distributions panel is a placeholder.** Weight and activation histograms need the
  calibration artifacts wired in; today the pane says so and draws nothing. Numbers are the probe's
  job (`docs/probe_fakequant.md`).
- **Models with no graph spec get no provenance marks.** Provenance (`⊕`, `⊘`, `transform`,
  `consequence`, `fused from`, `carved out of`) is read from `configs/graph/<model>.graph.yaml`.
  When there is none and `--spec` was not given, `model_outline.py` prints `note: no graph spec at
  …; patching with the plugin's own functions instead` and applies
  `replace_fused_linear_with_concat_linear` and `replace_up_block_conv_with_concat_conv` in the
  spec's place. The shapes, the keys, the tiers and both scale groups are still right, because they
  are read from the transformed model; the tree still marks added/retyped/removed rows, because
  those come from comparing the two trees; but nothing on disk says which transform produced what,
  so there is no `⊘ of …` on a `ConcatLinear`'s parts and no `(replace)` on its box. DreamShaper 7
  above is such a model.
- **A stale spec is a warning, not a stop.** `spec.validate_trace` failing prints `warning: …` and
  the tool goes on; `apply_graph_transforms` raises on its own if a path no longer resolves.
- **It is a picture of the configuration, not of a run.** Tiers and techniques are what
  `DiffusionQuantConfig.organize` resolves from the configs you passed -- and only those; pass a
  different `layers` rule and the picture changes with it. Nothing here proves the run applied
  them: for that, quantize and read the probe's hook inventory.
