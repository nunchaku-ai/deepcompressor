# -*- coding: utf-8 -*-
"""Turning a probe's records into something a person can read and poke at.

Two renderings, from the same records. The JSON is for scripting -- diffing two configurations,
tracking a number across runs. The HTML is for looking.

The HTML is one page holding every combination that was probed: each checkpoint against each
calibration sample. Two dropdowns choose which one is on screen, a third optionally puts a second
checkpoint beside it, and everything below re-renders from data already in the page. Nothing is
fetched and nothing is pre-rendered per combination -- there is one set of drawing routines and
one skeleton, and the selection only decides what they are handed. That is what makes comparing
two quantization settings a matter of changing a dropdown rather than of opening two files and
scrolling them in step.

The page is self-contained: the script is inline, the styles are inline, and the calibration
thumbnails are data URIs. It survives being copied off a training box, which is the only way
anyone is ever going to look at it.

Three choices in the drawing are worth stating, because they are what make the picture honest.

The values and the errors made on them are drawn on a *shared* horizontal axis. Given separate
axes each would fill its own frame and a catastrophic error would look exactly like a negligible
one; sharing the axis is what turns the pair into a comparison -- an error histogram nearly as
wide as the value histogram beside it is a module that has been destroyed, and it looks it.

The counts are drawn on a log scale, because quantization error is overwhelmingly near zero and
on a linear scale every histogram is one spike at the origin with the tails -- which are the
entire question -- invisible.

And when two checkpoints are compared, the error profiles are drawn against a *common* ceiling.
Normalising each to its own worst module would make every checkpoint look identically shaped and
hide the only thing the comparison is for.
"""

import html
import json
import re
import typing as tp

from ..nn.probe import Comparison, ModuleProbe

__all__ = [
    "render_json",
    "render_html",
    "build_payload",
    "thin_payload",
    "render_payload",
    "summarize",
    "Combination",
]


class Combination(tp.NamedTuple):
    """One probed pairing: a checkpoint run against a calibration sample."""

    checkpoint: str
    sample: str
    records: dict[str, ModuleProbe]


def summarize(records: dict[str, ModuleProbe]) -> dict[str, tp.Any]:
    """Reduce the records to the handful of numbers worth reading first.

    Args:
        records (`dict[str, ModuleProbe]`):
            The probe's records, keyed by module name.

    Returns:
        `dict[str, Any]`:
            Counts, the hook inventory, and the error quantiles.
    """
    # Not by hook count. A weight quantizer replaces the weight in place and attaches
    # nothing, so a projection quantized to four bits with its activations untouched has no
    # hooks -- and counting hooks alone reported seventy-six of those as full precision.
    unquantized = sorted(name for name, record in records.items() if not record.is_quantized)
    unmeasured = sorted(name for name, record in records.items() if record.output is None)
    inventory: dict[str, int] = {}
    for record in records.values():
        for hook in record.hooks:
            inventory[hook.kind] = inventory.get(hook.kind, 0) + 1
    return {
        "num_modules": len(records),
        "num_unhooked": len(unquantized),
        "unhooked": unquantized,
        "num_unmeasured": len(unmeasured),
        "unmeasured": unmeasured,
        "hook_inventory": dict(sorted(inventory.items(), key=lambda item: -item[1])),
        "hooks_per_module": _tally(record.num_quantizing_hooks for record in records.values()),
        "output_rel_l2": _quantiles([r.output.rel_l2 for r in records.values() if r.output is not None]),
        "weight_rel_l2": _quantiles([r.weight.rel_l2 for r in records.values() if r.weight is not None]),
        "input_rel_l2": _quantiles([r.input.rel_l2 for r in records.values() if r.input is not None]),
    }


def _tally(values: tp.Iterable[int]) -> dict[str, int]:
    counts: dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return {str(key): counts[key] for key in sorted(counts)}


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def at(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]

    return {
        "min": ordered[0],
        "p50": at(0.50),
        "p90": at(0.90),
        "p99": at(0.99),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _plain(value: tp.Any) -> tp.Any:
    if hasattr(value, "__dataclass_fields__"):
        return {name: _plain(getattr(value, name)) for name in value.__dataclass_fields__}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def render_json(records: dict[str, ModuleProbe], metadata: dict[str, tp.Any] | None = None) -> str:
    """Render one combination's records as JSON, for diffing two runs rather than for reading."""
    return json.dumps(
        {
            "metadata": metadata or {},
            "summary": summarize(records),
            "modules": {name: _plain(record) for name, record in sorted(records.items())},
        },
        indent=2,
        sort_keys=False,
    )


# region the payload the page renders itself from


def _round(value: float, digits: int = 5) -> float:
    """Trim a float to what a report can show, because the page carries thousands of them."""
    return round(float(value), digits) if abs(value) < 1e4 else float(f"{value:.{digits}g}")


def _pack_comparison(comparison: Comparison | None) -> dict[str, tp.Any] | None:
    if comparison is None:
        return None
    packed: dict[str, tp.Any] = {
        "e": _round(comparison.rel_l2, 8),
        "db": _round(comparison.snr_db, 2),
        "cos": _round(comparison.cosine, 8),
        "mx": _round(comparison.max_abs, 6),
    }
    return packed


def _pack_profile(profile: tp.Any) -> dict[str, tp.Any] | None:
    """Pack one per-channel profile; the keys are tiny because two ride on every module card."""
    if profile is None:
        return None
    return {"n": profile.channels, "b": profile.before, "a": profile.after, "z": profile.zeroed}


def _pack_module(record: ModuleProbe, histograms: bool) -> dict[str, tp.Any]:
    packed = {
        "n": record.name,
        "k": record.key,
        "t": record.kind,
        "s": record.shape,
        "q": record.num_quantizing_hooks,
        "wq": record.weight_is_quantized,
        "h": [
            {"k": hook.kind, "s": hook.stage, "d": hook.detail, "a": hook.active, "q": hook.quantizing}
            for hook in record.hooks
        ],
        "w": _pack_comparison(record.weight),
        "i": _pack_comparison(record.input),
        "o": _pack_comparison(record.output),
        "note": record.note,
    }
    if histograms and record.is_quantized:
        # A module quantization does not touch has nothing to profile: its card would be two
        # identical curves and a row of zeros. On the variant that leaves a whole role in bf16
        # those cards were most of the page, named there by the very --detail-match that exists
        # to show the same modules on the variant that does quantize them.
        packed["wp"] = _pack_profile(record.weight_profile)
        packed["ip"] = _pack_profile(record.input_profile)
    return packed


def _pack_records(records: dict[str, ModuleProbe]) -> dict[str, tp.Any]:
    """Pack one combination whole, every histogram included, ordered worst first.

    Nothing is dropped here. What a page can afford to carry is a question about the page, and it
    is answered in :func:`thin_payload` -- keeping it out of the packing is what lets a report be
    redrawn from a file instead of from another run of the model.
    """
    ordered = sorted(records.values(), key=lambda record: -(record.output.rel_l2 if record.output else -1.0))
    return {
        "summary": _plain(summarize(records)),
        "modules": [_pack_module(record, True) for record in ordered],
    }


# endregion
# region the page


_STYLE = """
:root { color-scheme: light dark; --fg:#1a1a1a; --bg:#fff; --muted:#6b7280; --line:#e5e7eb;
        --panel:#f8f9fb; --bad:#e45756; --ref:#4c78a8; --err:#e45756; --alt:#f2a341; --aft:#59a14f; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8e8ea; --bg:#131316; --muted:#9aa0aa; --line:#2c2c33; --panel:#1b1b20; }
}
:root[data-theme="dark"] { --fg:#e8e8ea; --bg:#131316; --muted:#9aa0aa; --line:#2c2c33; --panel:#1b1b20; }
:root[data-theme="light"] { --fg:#1a1a1a; --bg:#fff; --muted:#6b7280; --line:#e5e7eb; --panel:#f8f9fb; }
body { margin:0 auto; padding:2rem 1.25rem 5rem; color:var(--fg); background:var(--bg); max-width:74rem;
       font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif; }
h1 { font-size:1.6rem; margin:0 0 .3rem; }
h2 { font-size:1.1rem; margin:2.4rem 0 .6rem; padding-bottom:.35rem; border-bottom:1px solid var(--line); }
h3 { font-size:.95rem; margin:0 0 .2rem; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
     overflow-wrap:anywhere; }
p.lede, p.meta { color:var(--muted); margin:.15rem 0 .6rem; font-size:.85rem; }
p.note { color:var(--bad); font-size:.85rem; margin:.3rem 0; }

.chooser { display:flex; flex-wrap:wrap; gap:1rem; align-items:flex-end; background:var(--panel);
           border:1px solid var(--line); border-radius:10px; padding:1rem 1.1rem; margin:1.25rem 0; }
.chooser label { display:flex; flex-direction:column; gap:.25rem; font-size:.75rem; color:var(--muted); }
.chooser select { font:inherit; font-size:.85rem; padding:.35rem .5rem; border-radius:6px;
                  border:1px solid var(--line); background:var(--bg); color:var(--fg); max-width:26rem; }
.chooser figure { margin:0; display:flex; flex-direction:column; gap:.25rem; align-items:center; }
.chooser img { width:96px; height:96px; object-fit:cover; border-radius:6px; border:1px solid var(--line);
               display:block; background:var(--panel); }
.chooser figcaption { font-size:.7rem; color:var(--muted); }

.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(10.5rem,1fr)); gap:.75rem; margin:1rem 0; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:.8rem .95rem;
        display:flex; flex-direction:column; gap:.1rem; }
.card .value { font-size:1.45rem; font-weight:600; } .card .label { font-size:.78rem; }
.card .hint { font-size:.7rem; color:var(--muted); }
.card.warn .value { color:var(--bad); }

table { border-collapse:collapse; width:100%; font-size:.8rem; }
th,td { text-align:left; padding:.28rem .5rem; border-bottom:1px solid var(--line); vertical-align:middle; }
th { color:var(--muted); font-weight:500; white-space:nowrap; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
td.bad { color:var(--bad); font-weight:700; }
tr.pick { cursor:pointer; } tr.pick:hover { background:var(--panel); }
.scroll { overflow-x:auto; max-height:32rem; overflow-y:auto; }
.split { display:grid; grid-template-columns:repeat(auto-fit,minmax(17rem,1fr)); gap:1rem; }

.module { background:var(--panel); border:1px solid var(--line); border-radius:8px;
          padding:.9rem 1rem; margin:.8rem 0; }
ul.hooks { list-style:none; margin:.35rem 0 .7rem; padding:0; display:flex; flex-wrap:wrap; gap:.35rem; }
ul.hooks li { font-size:.72rem; border:1px solid var(--line); border-radius:999px; padding:.1rem .55rem;
              background:var(--bg); }
ul.hooks li.off { color:var(--muted); text-decoration:line-through; }
ul.hooks .stage { color:var(--muted); }
.swatch { display:inline-block; width:.6rem; height:.6rem; border-radius:2px; vertical-align:baseline; }
/* Three figures to a cell, at the size they were drawn for. The rule below makes a lone svg
   fill its container, which is right for the wide profile and wrong here: each of these
   would take the full width and they would stack, one enormous figure to a row. */
td.plot { line-height:0; }
td.plot svg { display:inline-block; width:auto; height:auto; margin:0 10px 4px 0; vertical-align:top; }
.swatch.ref { background:var(--ref); } .swatch.err { background:var(--err); } .swatch.alt { background:var(--alt); }
.swatch.aft { background:var(--aft); }
.empty { color:var(--muted); font-style:italic; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.95em; overflow-wrap:anywhere; }
svg { display:block; width:100%; height:auto; }
"""


_SCRIPT = r"""
const DATA = __PAYLOAD__;
const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

// --- shared drawing -------------------------------------------------------
// Every picture on the page comes out of these three, which is what lets the selection
// change without any of the layout below being rebuilt.

function svg(width, height, label) {
  const node = document.createElementNS(NS, "svg");
  node.setAttribute("viewBox", `0 0 ${width} ${height}`);
  // Given as attributes as well, so the element has a size of its own. Without one it fills
  // whatever holds it and, with the aspect ratio unlocked, stretches to fit -- which is what the
  // wide profile wants and what turned three small figures in a table cell into three enormous
  // ones stacked down the page.
  node.setAttribute("width", width);
  node.setAttribute("height", height);
  node.setAttribute("preserveAspectRatio", "none");
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", label);
  return node;
}

function rect(parent, x, y, w, h, fill, opacity) {
  const node = document.createElementNS(NS, "rect");
  node.setAttribute("x", x.toFixed(2)); node.setAttribute("y", y.toFixed(2));
  node.setAttribute("width", Math.max(w, 0.4).toFixed(2)); node.setAttribute("height", Math.max(h, 0).toFixed(2));
  node.setAttribute("fill", fill); if (opacity != null) node.setAttribute("opacity", opacity);
  parent.appendChild(node); return node;
}

function line(parent, x1, y1, x2, y2) {
  const node = document.createElementNS(NS, "line");
  node.setAttribute("x1", x1); node.setAttribute("y1", y1);
  node.setAttribute("x2", x2); node.setAttribute("y2", y2);
  node.setAttribute("stroke", "currentColor"); node.setAttribute("stroke-width", "0.5");
  node.setAttribute("opacity", "0.35"); parent.appendChild(node);
}

function text(parent, x, y, content, anchor) {
  const node = document.createElementNS(NS, "text");
  node.setAttribute("x", x); node.setAttribute("y", y); node.setAttribute("font-size", "10");
  node.setAttribute("fill", "currentColor"); node.setAttribute("opacity", "0.65");
  if (anchor) node.setAttribute("text-anchor", anchor);
  node.textContent = content; parent.appendChild(node);
}

function polygon(parent, points, colour, opacity) {
  const node = document.createElementNS(NS, "polygon");
  node.setAttribute("points", points.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" "));
  node.setAttribute("fill", colour); node.setAttribute("opacity", opacity);
  parent.appendChild(node);
}

function polyline(parent, points, colour) {
  const node = document.createElementNS(NS, "polyline");
  node.setAttribute("points", points.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" "));
  node.setAttribute("fill", "none"); node.setAttribute("stroke", colour); node.setAttribute("stroke-width", "1.5");
  parent.appendChild(node);
}

const GUTTER = 46;

// The SVDQuant paper's own figure: per-channel magnitude, in channel order. An outlier is a
// spike, and the channels beside it share its quantization scale -- when the spike sets that
// scale they sit below the smallest step and round to zero. Blue is the tensor before the step
// this row is about (smoothing for the input, the low-rank split for the weight); green is what
// the quantizer was actually given. The step's job is to make the green curve flat, so the
// figure shows it working or not. A red tick on the axis marks a channel that mostly rounded to
// zero -- and the spike standing over it is the reason it did.
function magnitudeProfile(p, width = 300, height = 92) {
  const node = svg(width, height + 16, "per-channel magnitude");
  if (!p || !p.b || !p.b.length) { node.setAttribute("opacity", "0.3"); return node; }
  const top = Math.max(...p.b, ...p.a, 1e-12);
  const X = (i, n) => GUTTER + (i + 0.5) / n * (width - GUTTER);
  const Y = (v) => height - v / top * height;
  polygon(node, [[GUTTER, height]].concat(p.b.map((v, i) => [X(i, p.b.length), Y(v)]))
                                  .concat([[width, height]]), getCSS("--ref"), 0.2);
  polyline(node, p.b.map((v, i) => [X(i, p.b.length), Y(v)]), getCSS("--ref"));
  polyline(node, p.a.map((v, i) => [X(i, p.a.length), Y(v)]), getCSS("--aft"));
  (p.z || []).forEach(([channel]) =>
    rect(node, GUTTER + channel / p.n * (width - GUTTER) - 1.25, height - 5, 2.5, 5, getCSS("--err")));
  line(node, GUTTER, height, width, height);
  text(node, GUTTER - 4, 9, fmt(top), "end");
  text(node, GUTTER - 4, height, "0", "end");
  text(node, GUTTER, height + 12, "0");
  text(node, width, height + 12, String(p.n), "end");
  text(node, (width + GUTTER) / 2, height + 12, "channel", "middle");
  return node;
}

// Every module's local output error, worst first. When two checkpoints are on screen they share
// a ceiling -- normalising each to its own worst module would hide the comparison entirely.
function profile(primary, secondary, width = 900, height = 130) {
  const node = svg(width, height, "per-module output error, worst first");
  const all = primary.concat(secondary || []);
  const ceiling = Math.max(...all, 1e-12);
  const draw = (values, colour, opacity) => {
    const ordered = values.slice().sort((a, b) => b - a);
    const step = width / Math.max(ordered.length, 1);
    ordered.forEach((v, i) => {
      const h = Math.max(v / ceiling * height, 0.5);
      rect(node, i * step, height - h, step, h, colour, opacity);
    });
  };
  if (secondary && secondary.length) draw(secondary, getCSS("--alt"), 0.85);
  draw(primary, getCSS("--err"), secondary && secondary.length ? 0.6 : 0.85);
  return node;
}

// --- helpers --------------------------------------------------------------
const cssCache = {};
function getCSS(name) {
  if (!(name in cssCache)) cssCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return cssCache[name] || "#888";
}
function fmt(v) {
  const small = v !== 0 && Math.abs(v) < 1e-3;
  return Math.abs(v) >= 1e4 || small ? v.toExponential(1) : v.toPrecision(3);
}
function pct(v) { return v == null ? "–" : (v * 100).toFixed(v < 0.001 ? 4 : 3) + "%"; }
function esc(s) {
  const d = document.createElement("div");
  d.textContent = s == null ? "" : String(s);
  return d.innerHTML;
}
function el(tag, cls, contents) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (contents != null) node.innerHTML = contents;
  return node;
}

function pairFor(checkpoint, sample) {
  const bySample = DATA.pairs[checkpoint];
  return bySample ? bySample[sample] : undefined;
}
function combination() { return pairFor($("checkpoint").value, $("sample").value); }
function comparison() {
  const other = $("against").value;
  return other ? pairFor(other, $("sample").value) : null;
}

// --- panels ---------------------------------------------------------------

function renderCards(pair) {
  const s = pair.summary, out = s.output_rel_l2 || {};
  const cards = [
    ["modules probed", String(s.num_modules), "", false],
    ["without a quantizing hook", String(s.num_unhooked),
     s.num_unhooked ? "these run in full precision" : "every module is covered", s.num_unhooked > 0],
    ["median output error", out.p50 == null ? "–" : pct(out.p50), "local, teacher-forced", false],
    ["99th percentile", out.p99 == null ? "–" : pct(out.p99), "the tail that shows in an image", false],
    ["worst module", out.max == null ? "–" : pct(out.max), "one module", false],
  ];
  $("cards").innerHTML = cards.map(([label, value, hint, warn]) =>
    `<div class="card${warn ? " warn" : ""}"><span class="value">${esc(value)}</span>` +
    `<span class="label">${esc(label)}</span><span class="hint">${esc(hint)}</span></div>`).join("");
  $("alarm").innerHTML = s.num_unhooked
    ? `<p class="note">${s.num_unhooked} module(s) are quantized by neither a hook nor a replaced ` +
      `weight, and will run in full ` +
      `precision: <code>${esc(s.unhooked.slice(0, 12).join(", "))}${s.unhooked.length > 12 ? " …" : ""}</code></p>`
    : "";
}

function renderInventory(pair) {
  const s = pair.summary;
  const inv = Object.entries(s.hook_inventory).map(([k, v]) => `<tr><th>${esc(k)}</th><td class="num">${v}</td></tr>`);
  const per = Object.entries(s.hooks_per_module).map(([k, v]) =>
    `<tr><th>${k} quantizing hook(s)</th><td class="num">${v} module(s)</td></tr>`);
  $("inventory").innerHTML =
    `<div><table><thead><tr><th>hook</th><th class="num">count</th></tr></thead><tbody>${
      inv.join("") || '<tr><td class="empty" colspan="2">nothing attached anywhere</td></tr>'}</tbody></table></div>` +
    `<div><table><thead><tr><th>coverage</th><th class="num">modules</th></tr></thead>` +
    `<tbody>${per.join("")}</tbody></table></div>`;
}

function renderProfile(pair, other) {
  const errs = (p) => p.modules.filter((m) => m.o).map((m) => m.o.e);
  $("profile").replaceChildren(profile(errs(pair), other ? errs(other) : null));
  $("profile-legend").innerHTML = other
    ? `<span class="swatch err"></span> ${esc($("checkpoint").selectedOptions[0].text)}` +
      ` &nbsp; <span class="swatch alt"></span> ${esc($("against").selectedOptions[0].text)} &mdash; shared ceiling`
    : "";
}

function moduleCard(module) {
  const card = el("section", "module");
  card.appendChild(el("h3", null, esc(module.n)));
  card.appendChild(el("p", "meta",
    `${esc(module.t)} &middot; ${module.s.join("×") || "–"} &middot; key <code>${esc(module.k)}</code>` +
    ` &middot; ${module.q} quantizing hook(s) of ${module.h.length}` +
    (module.wq ? " &middot; weight quantized in place" : "")));
  const hooks = el("ul", "hooks", module.h.map((h) =>
    `<li class="${h.a ? "on" : "off"}"><b>${esc(h.k)}</b> <span class="stage">${esc(h.s)}</span> ` +
    `${esc(h.d)}${h.a ? "" : " <i>(inactive)</i>"}</li>`).join("") || '<li class="off">nothing attached</li>');
  card.appendChild(hooks);
  const lost = []
    .concat(((module.ip && module.ip.z) || []).map(([c, f, e]) =>
      `input #${c} (${pct(f)} of it, ${pct(e)} of the energy)`))
    .concat(((module.wp && module.wp.z) || []).map(([c, f, e]) =>
      `weight in-channel #${c} (${pct(f)}, ${pct(e)} energy)`));
  if (lost.length) card.appendChild(el("p", "note", `rounded to zero: ${lost.join("; ")}`));
  if (module.note) card.appendChild(el("p", "note", esc(module.note)));

  const table = el("table", "scalars",
    '<thead><tr><th></th><th class="num">rel L2</th><th class="num">SNR</th><th class="num">cosine</th>' +
    '<th class="num">max err</th>' +
    '<th title="per-channel magnitude in channel order: before the step (blue) and as the ' +
    'quantizer received it (green), red ticks where a channel mostly rounded to zero">' +
    'channels <span class="swatch ref"></span> before vs ' +
    '<span class="swatch aft"></span> given</th></tr></thead>');
  const body = document.createElement("tbody");
  [["weight", module.w], ["input", module.i], ["output", module.o]].forEach(([label, cmp]) => {
    const row = document.createElement("tr");
    row.innerHTML = cmp
      ? `<th>${label}</th><td class="num">${pct(cmp.e)}</td><td class="num">${cmp.db.toFixed(1)} dB</td>` +
        `<td class="num">${cmp.cos.toFixed(6)}</td><td class="num">${fmt(cmp.mx)}</td><td class="plot"></td>`
      : `<th>${label}</th><td class="empty" colspan="5">not measured</td>`;
    if (cmp) {
      const profile = label === "weight" ? module.wp : label === "input" ? module.ip : null;
      if (profile) row.lastElementChild.appendChild(magnitudeProfile(profile));
    }
    body.appendChild(row);
  });
  table.appendChild(body);
  card.appendChild(table);
  return card;
}

function renderCards2(pair) {
  // Quantized and profiled. The second half alone would trust whatever an older measurements
  // file carries, and those were written before unquantized modules stopped being profiled.
  const detailed = pair.modules.filter((m) => (m.q > 0 || m.wq) && (m.wp || m.ip));
  $("worst-count").textContent = String(detailed.length);
  $("worst").replaceChildren(...detailed.map(moduleCard));
}

function renderTable(pair, other) {
  const byName = other ? Object.fromEntries(other.modules.map((m) => [m.n, m])) : null;
  const head =
    `<thead><tr><th>module</th>` +
    `<th class="num" title="hooks attached, and +w when the weight was replaced">quantized by</th>` +
    `<th class="num">weight</th>` +
    `<th class="num">input</th><th class="num">output</th>` +
    (byName ? `<th class="num">output (b)</th><th class="num">ratio</th>` : "") + `</tr></thead>`;
  const rows = pair.modules.map((m) => {
    const b = byName ? byName[m.n] : null;
    const ratio = b && b.o && m.o && b.o.e > 0 ? (m.o.e / b.o.e) : null;
    return `<tr class="pick" data-module="${esc(m.n)}"><td><code>${esc(m.n)}</code></td>` +
      `<td class="num ${m.q === 0 && !m.wq ? "bad" : ""}">${m.q}${m.wq ? "+w" : ""}</td>` +
      `<td class="num">${m.w ? pct(m.w.e) : "–"}</td><td class="num">${m.i ? pct(m.i.e) : "–"}</td>` +
      `<td class="num">${m.o ? pct(m.o.e) : "–"}</td>` +
      (byName ? `<td class="num">${b && b.o ? pct(b.o.e) : "–"}</td>` +
                `<td class="num">${ratio == null ? "–" : ratio.toFixed(2) + "×"}</td>` : "") + `</tr>`;
  });
  $("overview").innerHTML = `<table>${head}<tbody>${rows.join("")}</tbody></table>`;
  $("overview").querySelectorAll("tr.pick").forEach((row) => {
    row.addEventListener("click", () => showPinned(pair, row.dataset.module));
  });
}

function showPinned(pair, name) {
  const module = pair.modules.find((m) => m.n === name);
  if (!module) return;
  const host = $("pinned");
  host.replaceChildren(el("h2", null, "Pinned module"), moduleCard(module));
  if (!module.o || !module.o.ref) {
    host.appendChild(el("p", "note",
      "Histograms are kept only for the modules with the largest output error; this one has scalars only."));
  }
  // Guarded so the page can be driven headlessly, where scrolling does not exist.
  if (host.scrollIntoView) host.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderThumb() {
  const sample = DATA.samples.find((s) => s.id === $("sample").value);
  const figure = $("thumb");
  figure.innerHTML = sample && sample.thumb
    ? `<img src="${sample.thumb}" alt="calibration sample ${esc(sample.label)}">` +
      `<figcaption>${esc(sample.caption || sample.label)}</figcaption>`
    : `<figcaption class="empty">${sample ? esc(sample.caption || sample.label) : ""}</figcaption>`;
}

function render() {
  const pair = combination(), other = comparison();
  if (!pair) { $("cards").innerHTML = '<p class="empty">this combination was not probed</p>'; return; }
  renderThumb();
  renderCards(pair);
  renderInventory(pair);
  renderProfile(pair, other);
  renderCards2(pair);
  renderTable(pair, other);
  $("pinned").replaceChildren();
}

["checkpoint", "sample", "against"].forEach((id) => $(id).addEventListener("change", render));
render();
"""


def _options(entries: list[dict[str, tp.Any]], blank: str = "") -> str:
    pieces = [f'<option value="">{html.escape(blank)}</option>'] if blank else []
    pieces += [
        f'<option value="{html.escape(str(entry["id"]))}">{html.escape(str(entry["label"]))}</option>'
        for entry in entries
    ]
    return "".join(pieces)


def _nested_pairs(combinations: "tp.Sequence[Combination]") -> dict[str, dict[str, tp.Any]]:
    """Group the probed combinations by checkpoint and then by sample."""
    nested: dict[str, dict[str, tp.Any]] = {}
    for combination in combinations:
        nested.setdefault(combination.checkpoint, {})[combination.sample] = _pack_records(combination.records)
    return nested


def build_payload(
    combinations: tp.Sequence["Combination"],
    checkpoints: list[dict[str, tp.Any]],
    samples: list[dict[str, tp.Any]],
    metadata: dict[str, tp.Any] | None = None,
) -> dict[str, tp.Any]:
    """Everything that was measured, in the shape the page reads, before anything is dropped.

    This is the expensive half's whole output. Written out beside the report, it is what a later
    run of :func:`render_payload` redraws from -- so a change to the page costs a second instead
    of the hours it takes to quantize a model again to ask it the same questions.
    """
    return {
        "metadata": metadata or {},
        "checkpoints": checkpoints,
        "samples": samples,
        # Nested rather than keyed on a joined string. The separator used to be U+241F, which is
        # unambiguous in a file and worthless over HTTP: served without a charset the page is read
        # as latin-1, the separator comes back as three characters, every lookup misses, and the
        # page renders "this combination was not probed" for data that is right there. Nesting has
        # no separator to decode.
        "pairs": _nested_pairs(combinations),
    }


def thin_payload(
    payload: dict[str, tp.Any], *, detail: int = 24, detail_match: str = ""
) -> dict[str, tp.Any]:
    """Drop the histograms the page will not draw, and leave every scalar alone.

    Every module carries its scalars, which are small and are what the table and the profile are
    drawn from. Histograms are a few hundred numbers each and there are six per module, so they
    are kept for a few and dropped for the rest. A page that carried all of them for a
    nine-billion-parameter model would be tens of megabytes and would open like one.

    Which few is the question. Ranking by error answers "what is worst", which is the right
    question when the report is a health check and the wrong one when it is an experiment: a
    change that made a hundred modules slightly worse puts none of them near the top, and the
    modules the experiment is about are exactly the ones that do not stand out. ``detail_match``
    names them outright, by pattern, so they are kept whatever they rank.
    """
    always = re.compile(detail_match) if detail_match else None
    thinned = dict(payload)
    thinned["pairs"] = {
        checkpoint: {sample: _thin_records(pair, detail, always) for sample, pair in by_sample.items()}
        for checkpoint, by_sample in payload.get("pairs", {}).items()
    }
    return thinned


def _thin_records(
    pair: dict[str, tp.Any], detail: int, always: "re.Pattern[str] | None"
) -> dict[str, tp.Any]:
    """One combination, thinned. The modules arrive worst first, so the top of the list is kept."""
    modules = pair.get("modules", [])
    keep = set(range(min(max(detail, 0), len(modules))))
    if always is not None:
        keep |= {index for index, module in enumerate(modules) if always.search(module["n"])}
    return {
        **pair,
        "modules": [
            module if index in keep else _without_figures(module) for index, module in enumerate(modules)
        ],
    }


MODULE_FIELDS = ("n", "k", "t", "s", "q", "wq", "h", "w", "i", "o", "note")
"""What a module without a card keeps at the top level -- names, hooks, and the comparisons,
which are themselves thinned to scalars below. Stated as what to keep, like `SCALARS`, so a
figure added later cannot leak onto pages that will never draw it."""

SCALARS = ("e", "db", "cos", "mx")
"""What every module carries whether or not it gets a card: relative error, decibels, cosine, and
the largest single error. Four numbers, and the table and the profile are drawn from them."""


def _without_figures(module: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """Keep the scalars, drop everything else.

    Stated as what to keep rather than what to drop. It used to name the two histograms to remove,
    which meant a figure added later was kept for every module in the model by default -- and it
    was: the first two figures added after that carried 2.2 MiB of a 2.8 MiB page for modules that
    have no card to draw them on. A list of four scalars does not have that failure mode.
    """
    stripped = {key: module[key] for key in MODULE_FIELDS if key in module}
    for field in ("w", "i", "o"):
        comparison = stripped.get(field)
        if isinstance(comparison, dict):
            stripped[field] = {key: value for key, value in comparison.items() if key in SCALARS}
    return stripped


def render_html(
    combinations: tp.Sequence[Combination],
    checkpoints: list[dict[str, tp.Any]],
    samples: list[dict[str, tp.Any]],
    metadata: dict[str, tp.Any] | None = None,
    *,
    detail: int = 24,
    detail_match: str = "",
) -> str:
    """Render every probed combination as one self-contained, selectable HTML page.

    Args:
        combinations (`Sequence[Combination]`):
            The probed pairings. A pairing that was not probed simply cannot be selected.
        checkpoints (`list[dict]`):
            The checkpoints, each ``{"id", "label"}`` and whatever else is worth showing.
        samples (`list[dict]`):
            The calibration samples, each ``{"id", "label"}`` and optionally ``"thumb"``, a data
            URI, and ``"caption"``.
        metadata (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
            Whatever identifies the run as a whole.
        detail (`int`, *optional*, defaults to `24`):
            How many of the worst modules per combination carry histograms. Every module carries
            its scalars regardless, so the table and the profile are always complete.
        detail_match (`str`, *optional*, defaults to `""`):
            A regular expression naming modules that carry histograms whatever they rank. What is
            worst and what an experiment is about are rarely the same modules -- a change that
            barely moves the error puts nothing near the top -- so the ones being studied are
            asked for by name.

    Returns:
        `str`:
            The page, complete and needing nothing else.
    """
    return render_payload(
        thin_payload(
            build_payload(combinations, checkpoints, samples, metadata),
            detail=detail,
            detail_match=detail_match,
        )
    )


def render_payload(payload: dict[str, tp.Any]) -> str:
    """Draw the page from a payload, having measured nothing.

    The half of the report that is cheap. Given the file :func:`build_payload` wrote, this redraws
    the page as many times as the page needs changing, without a model, a GPU, or a checkpoint.

    Args:
        payload (`dict[str, Any]`):
            What :func:`build_payload` produced, thinned or not.

    Returns:
        `str`:
            The page, complete and needing nothing else.
    """
    metadata = payload.get("metadata") or {}
    checkpoints = payload.get("checkpoints") or []
    samples = payload.get("samples") or []
    facts = "".join(
        f"<tr><th>{html.escape(str(key))}</th><td><code>{html.escape(str(value))}</code></td></tr>"
        for key, value in metadata.items()
    )
    script = _SCRIPT.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    return f"""<meta charset="utf-8">
<title>Fake quantization probe</title>
<style>{_STYLE}</style>
<h1>Fake quantization probe</h1>
<p class="lede">One forward pass over one calibration sample. Every module is run twice &mdash; as it now
stands, and with its original weight restored and its hooks paused &mdash; on the same input, so each
error below is that module's own and not the drift it inherited from the modules before it.</p>

<div class="chooser">
  <label>fake-quantized weights<select id="checkpoint">{_options(checkpoints)}</select></label>
  <label>calibration sample<select id="sample">{_options(samples)}</select></label>
  <label>compare against<select id="against">{_options(checkpoints, blank="— nothing —")}</select></label>
  <figure id="thumb"></figure>
</div>

<div class="cards" id="cards"></div>
<div id="alarm"></div>

<h2>What is attached</h2>
<p class="lede">Fake quantization is hooks: an input quantizer is a pre-forward hook, an output quantizer a
post-forward hook, a low-rank branch both. This is read off the model itself, not off the configuration
that was meant to produce it.</p>
<div class="split" id="inventory"></div>

<h2>Where the error is</h2>
<p class="lede">Every module's local output error, worst first. A few tall bars mean a handful of modules to
look at; a flat profile means the budget is simply too tight.</p>
<div id="profile"></div>
<p class="meta" id="profile-legend"></p>

<h2>The worst <span id="worst-count"></span> modules</h2>
<p class="lede">For each, the per-channel magnitudes <span class="swatch ref"></span> before the step the
row is about &mdash; smoothing for the input, the low-rank split for the weight &mdash; and
<span class="swatch aft"></span> as the quantizer received them. The step's job is a flat green curve; a
red tick marks a channel that mostly rounded to zero, and the note above names it with how much of the
tensor's energy it carried.</p>
<div id="worst"></div>

<h2>Every module</h2>
<p class="lede">Click a row to pin it below.</p>
<div class="scroll" id="overview"></div>
<div id="pinned"></div>

<h2>The run</h2>
<div class="scroll"><table>{facts}</table></div>
<script>{script}</script>
"""


# endregion
