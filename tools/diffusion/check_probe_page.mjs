// Load a probe report in a real DOM, drive every control, and assert what came out.
//
// The page draws itself from an embedded payload, so none of its behaviour is reachable from the
// Python tests: a wrong element id, a null dereference, a comparison column that never appears
// would show up only here, or in front of whoever opened the report.
//
// Needs a DOM. From the repository root:
//
//     npm install jsdom
//     node tools/diffusion/check_probe_page.mjs reports/fakequant-probe.html
//
// It expects the checkpoints the demo builder produces, one of which is deliberately missing its
// feed-forward quantizers -- run tools/diffusion/make_probe_demo.py to get a page to check.
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";

const html = readFileSync(process.argv[2] ?? "probe-demo.html", "utf8");
const errors = [];
const dom = new JSDOM(html, { runScripts: "dangerously", pretendToBeVisual: true });
dom.virtualConsole.on("jsdomError", (e) => errors.push(String(e)));
const { document } = dom.window;

const fail = (message) => { console.error("FAIL:", message); process.exitCode = 1; };
const ok = (condition, message) => (condition ? console.log("  ok:", message) : fail(message));

const select = (id, value) => {
  const node = document.getElementById(id);
  node.value = value;
  node.dispatchEvent(new dom.window.Event("change"));
};

const checkpoints = [...document.getElementById("checkpoint").options].map((o) => o.value);
const samples = [...document.getElementById("sample").options].map((o) => o.value);
console.log(`checkpoints: ${checkpoints.join(", ")}`);
console.log(`samples:     ${samples.join(", ")}`);

// Every combination has to render without throwing and has to produce a different picture.
const seen = new Set();
for (const checkpoint of checkpoints) {
  for (const sample of samples) {
    select("checkpoint", checkpoint);
    select("sample", sample);
    const cards = document.getElementById("cards").textContent.trim();
    const rows = document.querySelectorAll("#overview tr.pick").length;
    const bars = document.querySelectorAll("#profile rect").length;
    const plots = document.querySelectorAll("#worst svg").length;
    if (!cards || !rows || !bars || !plots) {
      fail(`${checkpoint} / ${sample}: cards=${!!cards} rows=${rows} profileBars=${bars} plots=${plots}`);
    }
    seen.add(cards + "|" + document.getElementById("overview").textContent.slice(0, 400));
  }
}
ok(seen.size === checkpoints.length * samples.length,
   `each of the ${checkpoints.length * samples.length} combinations renders differently (${seen.size} distinct)`);

// The uncovered-module alarm has to fire on the checkpoint that skipped the feed-forward, and
// only on that one. This is the thing the whole report exists to catch.
select("checkpoint", "int4");
select("sample", "0");
ok(document.getElementById("alarm").textContent.trim() === "", "no alarm when every module is covered");
select("checkpoint", "int4 ffn skipped");
const alarm = document.getElementById("alarm").textContent;
ok(/full precision/.test(alarm) && /fc/.test(alarm), `alarm names the skipped modules: ${alarm.slice(0, 90)}…`);
ok([...document.querySelectorAll("#overview td.bad")].length > 0, "the table marks them too");

// Comparison mode: the extra columns appear, the ratio is finite, both profiles are drawn.
select("checkpoint", "int4");
select("against", "int8");
const headers = [...document.querySelectorAll("#overview th")].map((t) => t.textContent);
ok(headers.includes("output (b)") && headers.includes("ratio"), "comparison adds its columns");
const ratios = [...document.querySelectorAll("#overview tr.pick")]
  .map((r) => r.lastElementChild.textContent).filter((t) => t !== "–");
ok(ratios.length > 0 && ratios.every((t) => /^[\d.]+×$/.test(t)), `ratios are numbers (e.g. ${ratios[0]})`);
ok(/shared ceiling/.test(document.getElementById("profile-legend").textContent), "the legend says the axis is shared");
select("against", "");
ok(![...document.querySelectorAll("#overview th")].some((t) => t.textContent === "ratio"),
   "clearing the comparison removes the columns");

// Clicking a row pins that module.
const row = document.querySelectorAll("#overview tr.pick")[3];
const name = row.dataset.module;
row.dispatchEvent(new dom.window.MouseEvent("click", { bubbles: true }));
ok(document.querySelector("#pinned h3")?.textContent === name, `clicking a row pins it (${name})`);

// Histograms: kept for the detailed modules, and each one actually has bars.
select("checkpoint", "int4");
const plots = [...document.querySelectorAll("#worst svg")];
ok(plots.length >= 3, `${plots.length} histograms drawn`);
ok(plots.every((s) => s.querySelectorAll("rect").length > 0 || s.getAttribute("opacity") === "0.3"),
   "every histogram has bars");

// The low-rank branch has to show up as an attached hook, named.
ok(/low-rank branch/.test(document.getElementById("worst").textContent), "branches are named in the cards");

ok(errors.length === 0, `no script errors${errors.length ? ": " + errors[0] : ""}`);
if (!process.exitCode) console.log("\nPASS");
