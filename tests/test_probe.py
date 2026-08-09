# -*- coding: utf-8 -*-
"""The probe has to report what is attached and what it costs, and be right about both."""

import json
import tempfile
import unittest

import torch
import torch.nn as nn

from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.nn.probe import Comparison, Distribution, FakeQuantProbe, describe_hooks, unwrap_weight_module
from deepcompressor.nn.probe_report import Combination, render_html, render_json, summarize
from deepcompressor.utils.hooks.branch import AccumBranchHook


class _RoundToStep:
    """A stand-in for a quantizer: rounds onto a fixed grid, and can be turned off."""

    def __init__(self, step: float, enabled: bool = True) -> None:
        self.step, self.enabled, self.key = step, enabled, "x"
        self.config = None

    def is_enabled(self) -> bool:
        return self.enabled

    def get_input_packager(self):
        return None

    def get_output_packager(self):
        return None

    def process(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.round(tensor / self.step) * self.step


def _model(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 8, bias=True))


def _keyed(model: nn.Sequential) -> list[tuple[str, str, nn.Module]]:
    return [("linear", name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear)]


def _originals(model: nn.Sequential) -> dict[str, torch.Tensor]:
    linears = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    return {f"{name}.weight": m.weight.detach().clone() for name, m in linears}


class HookInventoryTest(unittest.TestCase):
    def test_a_bare_module_reports_nothing_attached(self) -> None:
        self.assertEqual(describe_hooks(nn.Linear(4, 4)), [])

    def test_a_quantizer_is_named_by_what_it_does(self) -> None:
        from deepcompressor.utils.hooks.processor import ProcessHook

        module = nn.Linear(4, 4)
        ProcessHook(_RoundToStep(0.1)).register(module)
        (info,) = describe_hooks(module)
        self.assertEqual(info.kind, "input quantizer")
        self.assertEqual(info.stage, "pre")
        self.assertTrue(info.quantizing)
        self.assertTrue(info.active)

    def test_an_output_quantizer_is_distinguished_from_an_input_one(self) -> None:
        from deepcompressor.utils.hooks.processor import ProcessHook

        module = nn.Linear(4, 4)
        ProcessHook(_RoundToStep(0.1), is_output=True).register(module)
        (info,) = describe_hooks(module)
        self.assertEqual(info.kind, "output quantizer")
        self.assertEqual(info.stage, "post")

    def test_a_disabled_quantizer_is_attached_but_reported_inert(self) -> None:
        """The count alone would say this module is covered. It is not, and the report says so."""
        from deepcompressor.utils.hooks.processor import ProcessHook

        module = nn.Linear(4, 4)
        ProcessHook(_RoundToStep(0.1, enabled=False)).register(module)
        (info,) = describe_hooks(module)
        self.assertFalse(info.active)

    def test_a_branch_is_counted_once_and_reported_as_both_stages(self) -> None:
        module = nn.Linear(4, 4)
        branch = LowRankBranch(4, 4, rank=2, weight=module.weight.detach())
        AccumBranchHook(branch).register(module)
        (info,) = describe_hooks(module)
        self.assertEqual(info.kind, "low-rank branch")
        self.assertEqual(info.stage, "pre+post")
        self.assertIn("rank 2", info.detail)

    def test_hooks_are_reported_in_the_order_they_run(self) -> None:
        from deepcompressor.utils.hooks.processor import ProcessHook

        module = nn.Linear(4, 4)
        AccumBranchHook(None).register(module)
        ProcessHook(_RoundToStep(0.1)).register(module)
        kinds = [info.kind for info in describe_hooks(module)]
        self.assertEqual(kinds, ["low-rank branch", "input quantizer"])


class SummaryTest(unittest.TestCase):
    def test_an_exact_match_is_reported_as_no_error(self) -> None:
        tensor = torch.randn(64)
        comparison = Comparison.of(tensor, tensor)
        self.assertEqual(comparison.rel_l2, 0.0)
        self.assertAlmostEqual(comparison.cosine, 1.0, places=5)
        self.assertGreater(comparison.snr_db, 200.0)

    def test_a_constant_tensor_still_produces_a_histogram(self) -> None:
        """A zero error is the common case and it must not be a special case downstream."""
        distribution = Distribution.of(torch.zeros(32), bins=8)
        self.assertEqual(len(distribution.counts), 8)
        self.assertEqual(sum(distribution.counts), 32)

    def test_the_relative_error_is_the_ratio_of_norms(self) -> None:
        reference = torch.ones(100)
        quantized = reference + 0.1
        self.assertAlmostEqual(Comparison.of(quantized, reference).rel_l2, 0.1, places=5)

    def test_the_histogram_counts_every_element(self) -> None:
        distribution = Distribution.of(torch.randn(1000), bins=16)
        self.assertEqual(sum(distribution.counts), 1000)


class MeasurementTest(unittest.TestCase):
    def test_an_unquantized_model_shows_no_error_anywhere(self) -> None:
        """The probe's own machinery must not perturb what it measures."""
        model = _model()
        with FakeQuantProbe(_keyed(model), _originals(model)) as probe:
            model(torch.randn(4, 16))
        self.assertEqual(len(probe.records), 2)
        for record in probe.records.values():
            self.assertEqual(record.note, "")
            self.assertEqual(record.weight.rel_l2, 0.0)
            self.assertEqual(record.output.rel_l2, 0.0)
            self.assertEqual(record.num_quantizing_hooks, 0)

    def test_a_quantized_weight_is_measured_against_the_original(self) -> None:
        model = _model()
        originals = _originals(model)
        with torch.no_grad():
            for module in model:
                module.weight.data = torch.round(module.weight.data / 0.05) * 0.05
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        for record in probe.records.values():
            self.assertGreater(record.weight.rel_l2, 0.0)
            # The output error is caused by the weight error, so it must be there too, and the
            # two are of the same order -- a Linear does not amplify a small weight perturbation.
            self.assertGreater(record.output.rel_l2, 0.0)
            self.assertLess(record.output.rel_l2, record.weight.rel_l2 * 10)

    def test_the_input_quantizer_is_measured_and_the_weight_is_not_blamed_for_it(self) -> None:
        from deepcompressor.utils.hooks.processor import ProcessHook

        model = _model()
        originals = _originals(model)
        ProcessHook(_RoundToStep(0.25)).register(model[0])
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        first = probe.records["0"]
        self.assertEqual(first.weight.rel_l2, 0.0, "no weight was quantized, so none should be blamed")
        self.assertGreater(first.input.rel_l2, 0.0)
        self.assertGreater(first.output.rel_l2, 0.0)
        self.assertEqual(first.num_quantizing_hooks, 1)

    def test_the_measurement_is_local_rather_than_accumulated(self) -> None:
        """The second layer is fed a corrupted input but is itself untouched, and must read clean.

        This is the property the whole report rests on: without it one bad layer makes every
        layer after it look bad, and the report points at the victims rather than the culprit.
        """
        from deepcompressor.utils.hooks.processor import ProcessHook

        model = _model()
        originals = _originals(model)
        ProcessHook(_RoundToStep(0.5), is_output=True).register(model[0])
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        self.assertGreater(probe.records["0"].output.rel_l2, 0.0, "the culprit")
        self.assertEqual(probe.records["1"].output.rel_l2, 0.0, "the victim was blamed for its input")

    def test_the_probe_leaves_the_model_exactly_as_it_found_it(self) -> None:
        from deepcompressor.utils.hooks.processor import ProcessHook

        model = _model()
        originals = _originals(model)
        hook = ProcessHook(_RoundToStep(0.25))
        hook.register(model[0])
        with torch.no_grad():
            model[0].weight.data = torch.round(model[0].weight.data / 0.05) * 0.05
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        sample = torch.randn(4, 16)
        expected = model(sample)

        with FakeQuantProbe(_keyed(model), originals):
            model(sample)

        self.assertTrue(hook.activated, "a paused hook was left paused")
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter, before[name]), f"{name} was left modified")
        self.assertTrue(torch.equal(model(sample), expected), "the model no longer computes what it did")
        self.assertEqual(len(model[0]._forward_pre_hooks), 1, "a probe hook was left behind")
        self.assertEqual(len(model[0]._forward_hooks), 0, "a probe hook was left behind")

    def test_a_low_rank_branch_shows_up_as_the_compensation_it_is(self) -> None:
        """The branch is supposed to buy back what the weight quantizer lost."""
        model = _model()
        originals = _originals(model)
        with torch.no_grad():
            residual = model[0].weight.detach().clone()
            model[0].weight.data = torch.zeros_like(residual)
        branch = LowRankBranch(16, 16, rank=16, weight=residual)
        AccumBranchHook(branch).register(model[0])
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        record = probe.records["0"]
        self.assertAlmostEqual(record.weight.rel_l2, 1.0, places=4, msg="the weight was zeroed")
        self.assertLess(record.output.rel_l2, 1e-2, "a full-rank branch restores the output the weight lost")

    def test_a_module_with_no_original_weight_is_noted_rather_than_dropped(self) -> None:
        model = _model()
        with FakeQuantProbe(_keyed(model), {}) as probe:
            model(torch.randn(4, 16))
        for record in probe.records.values():
            self.assertIsNone(record.output)
            self.assertIn("original weight", record.note)

    def test_a_module_that_never_runs_is_still_inventoried(self) -> None:
        """A module the forward pass does not reach has no error, and that is worth seeing."""
        model = _model()
        keyed = _keyed(model) + [("linear", "unreached", nn.Linear(4, 4))]
        with FakeQuantProbe(keyed, _originals(model)) as probe:
            model(torch.randn(4, 16))
        self.assertIn("unreached", probe.records)
        self.assertIsNone(probe.records["unreached"].output)

    def test_the_shift_wrapper_is_seen_through(self) -> None:
        from deepcompressor.nn.patch.linear import ShiftedLinear

        shifted = ShiftedLinear(4, 4, shift=0.5)
        self.assertIs(unwrap_weight_module(shifted), shifted.linear)


class ReportTest(unittest.TestCase):
    def _records(self):
        from deepcompressor.utils.hooks.processor import ProcessHook

        model = _model()
        originals = _originals(model)
        ProcessHook(_RoundToStep(0.25)).register(model[0])
        with torch.no_grad():
            model[0].weight.data = torch.round(model[0].weight.data / 0.05) * 0.05
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        return probe.records

    def test_the_summary_finds_the_module_nothing_is_attached_to(self) -> None:
        summary = summarize(self._records())
        self.assertEqual(summary["num_modules"], 2)
        self.assertEqual(summary["unhooked"], ["1"], "the second layer has no quantizer and must be called out")
        self.assertEqual(summary["hook_inventory"], {"input quantizer": 1})

    def test_the_json_round_trips(self) -> None:
        parsed = json.loads(render_json(self._records(), {"model": "test"}))
        self.assertEqual(parsed["metadata"]["model"], "test")
        self.assertIn("0", parsed["modules"])
        self.assertIn("counts", parsed["modules"]["0"]["weight"]["error"])

    def _page(self, combinations=None, **kwargs):
        combinations = combinations or [Combination("a", "0", self._records())]
        checkpoints = [{"id": c.checkpoint, "label": c.checkpoint} for c in combinations]
        samples = [{"id": c.sample, "label": c.sample} for c in combinations]
        return render_html(combinations, checkpoints=checkpoints, samples=samples, **kwargs)

    def test_the_page_reaches_for_nothing_outside_itself(self) -> None:
        """It gets copied off the machine that made it; whatever it needs travels with it.

        The SVG namespace is a URL and is not a request, so what this looks for is the things
        that would actually load: a remote source, a stylesheet, a fetch.
        """
        page = self._page(metadata={"model": "test"})
        for reach in ('src="http', "src='http", 'href="http', "<link", "@import", "fetch(", "XMLHttpRequest"):
            self.assertNotIn(reach, page, f"the page tries to load {reach}")
        for url in ("http://", "https://"):
            self.assertNotIn(url, page.replace('"http://www.w3.org/2000/svg"', ""), "an unexpected URL")

    def test_the_page_carries_a_dropdown_for_each_axis(self) -> None:
        page = self._page()
        for select in ('id="checkpoint"', 'id="sample"', 'id="against"'):
            self.assertIn(select, page)

    def test_every_probed_combination_is_in_the_payload(self) -> None:
        records = self._records()
        page = self._page([Combination("a", "0", records), Combination("b", "1", records)])
        self.assertIn('"a\\u241f0"', page)
        self.assertIn('"b\\u241f1"', page)

    def test_the_payload_flags_the_module_nothing_is_attached_to(self) -> None:
        """The alarm is drawn by the script, so what the test can check is what it is drawn from."""
        payload = self._payload(self._page())
        pair = payload["pairs"]["a␟0"]
        self.assertEqual(pair["summary"]["unhooked"], ["1"])

    def test_histograms_are_kept_only_where_they_will_be_looked_at(self) -> None:
        """All the scalars, few of the histograms -- a page carrying every one would not open."""
        payload = self._payload(self._page(detail=1))
        modules = payload["pairs"]["a␟0"]["modules"]
        self.assertEqual(len(modules), 2, "every module keeps its scalars")
        self.assertIn("ref", modules[0]["o"], "the worst module keeps its histograms")
        self.assertNotIn("ref", modules[1]["o"], "the rest do not")

    def test_the_modules_are_packed_worst_first(self) -> None:
        errors = [m["o"]["e"] for m in self._payload(self._page())["pairs"]["a␟0"]["modules"]]
        self.assertEqual(errors, sorted(errors, reverse=True))

    @staticmethod
    def _payload(page: str) -> dict:
        start = page.index("const DATA = ") + len("const DATA = ")
        return json.loads(page[start : page.index("\n", start)].rstrip(";"))

    def test_the_report_can_be_written_to_disk(self) -> None:
        from deepcompressor.app.diffusion.probe import write_probe_report

        with tempfile.TemporaryDirectory() as dirpath:
            json_path, html_path = write_probe_report(self._records(), dirpath, metadata={"model": "test"})
            self.assertTrue(json.loads(open(json_path).read())["summary"])
            self.assertIn('id="checkpoint"', open(html_path).read())


if __name__ == "__main__":
    unittest.main()
