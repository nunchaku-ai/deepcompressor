# -*- coding: utf-8 -*-
"""The probe has to report what is attached and what it costs, and be right about both."""

import json
import tempfile
import unittest

import torch
import torch.nn as nn

from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.nn.probe import Comparison, Distribution, FakeQuantProbe, describe_hooks, unwrap_weight_module
from deepcompressor.nn.probe_report import (
    Combination,
    build_payload,
    render_html,
    render_json,
    render_payload,
    summarize,
    thin_payload,
)
from deepcompressor.quantizer.processor import Quantizer
from deepcompressor.utils.hooks.branch import AccumBranchHook


class _RoundToStep(Quantizer):
    """A stand-in for a quantizer: rounds onto a fixed grid, and can be turned off.

    It is a real ``Quantizer`` because the probe now sorts hooks by what they process, and a
    stand-in that is not one would be testing the wrong branch of that decision.
    """

    def __init__(self, step: float, enabled: bool = True) -> None:
        super().__init__(None, key="x")
        self.step, self.enabled = step, enabled

    def is_enabled(self) -> bool:
        return self.enabled

    def get_input_packager(self):
        return None

    def get_output_packager(self):
        return None

    def process(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.round(tensor / self.step) * self.step


class _ScaleDown:
    """A stand-in for smoothing: divides the input by the scale the weight was multiplied by.

    Not a quantizer, and the difference is the whole point. Its counterpart lives in the weight,
    so the two are one operation split in half -- a reference forward that runs the weight
    without this is not the module, it is the module times the scale.
    """

    def __init__(self, scale: torch.Tensor) -> None:
        self.scale = scale

    def is_enabled(self) -> bool:
        return True

    def get_input_packager(self):
        return None

    def get_output_packager(self):
        return None

    def process(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor / self.scale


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
        """The branch is part of the weight, so the weight row has to count it.

        The extreme case makes the point: move the whole matrix into a full-rank branch and leave
        zeros behind. Nothing was approximated -- the module applies exactly what it applied
        before -- so the weight error is zero. Reading the stored tensor on its own would call
        that a total loss, which is how a 42.8% weight error was once reported for a quantizer
        that costs 9.9%.
        """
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
        self.assertLess(record.weight.rel_l2, 1e-4, "the branch was not counted as part of the weight")
        self.assertLess(record.output.rel_l2, 1e-2, "a full-rank branch restores the output the weight lost")
        # What the stored tensor alone would have said, which is the number the report used to
        # carry. Stated here so the difference between the two is on the record.
        stored = (model[0].weight.detach() - originals["0.weight"]).norm() / originals["0.weight"].norm()
        self.assertAlmostEqual(stored.item(), 1.0, places=4)

    def test_a_partial_branch_leaves_the_quantizer_error_behind(self) -> None:
        """The usual case: the branch takes some of the matrix, the rest is quantized.

        What must survive is the quantizer's error and only that -- the split itself is not a
        loss, however much of the matrix it moves.
        """
        model = _model()
        originals = _originals(model)
        whole = originals["0.weight"]
        with torch.no_grad():
            low_rank = LowRankBranch(16, 16, rank=4, weight=whole)
            taken = low_rank.get_effective_weight()
            # The residual, rounded onto a coarse grid: this is the only approximation here.
            residual = whole - taken
            model[0].weight.data = torch.round(residual / 0.05) * 0.05
        AccumBranchHook(low_rank).register(model[0])
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        expected = ((model[0].weight.detach() + taken) - whole).norm() / whole.norm()
        self.assertAlmostEqual(probe.records["0"].weight.rel_l2, expected.item(), places=5)
        # And the split alone, which is most of what the stored tensor differs by, is not error.
        split = (residual - whole).norm() / whole.norm()
        self.assertGreater(split.item(), expected.item() * 2, "the split has to dominate for this to mean anything")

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


class CoverageTest(unittest.TestCase):
    """A quantized weight is quantization, and it attaches nothing to say so.

    Weight-only quantization writes the quantized weight into the module and leaves it otherwise
    untouched. By hook count that is indistinguishable from a module nothing was done to -- which
    is how a real report came to announce seventy-six correctly quantized projections as running
    in full precision. Only the weight tells the two apart.
    """

    def test_a_weight_only_quantized_module_counts_as_covered(self) -> None:
        model = _model()
        originals = _originals(model)
        with torch.no_grad():
            model[0].weight.data = torch.round(model[0].weight.data / 0.05) * 0.05
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        record = probe.records["0"]
        self.assertEqual(record.num_quantizing_hooks, 0, "weight quantization attaches nothing")
        self.assertTrue(record.weight_is_quantized)
        self.assertTrue(record.is_quantized, "a quantized weight was reported as full precision")

    def test_a_module_nothing_was_done_to_is_still_uncovered(self) -> None:
        model = _model()
        with FakeQuantProbe(_keyed(model), _originals(model)) as probe:
            model(torch.randn(4, 16))
        record = probe.records["1"]
        self.assertFalse(record.weight_is_quantized)
        self.assertFalse(record.is_quantized)

    def test_hooks_alone_still_count(self) -> None:
        """Activations quantized, weight untouched -- covered, by the other mechanism."""
        from deepcompressor.utils.hooks.processor import ProcessHook

        model = _model()
        ProcessHook(_RoundToStep(0.25)).register(model[0])
        with FakeQuantProbe(_keyed(model), _originals(model)) as probe:
            model(torch.randn(4, 16))
        record = probe.records["0"]
        self.assertFalse(record.weight_is_quantized)
        self.assertTrue(record.is_quantized)

    def test_the_summary_no_longer_blames_a_weight_only_module(self) -> None:
        model = _model()
        originals = _originals(model)
        with torch.no_grad():
            model[0].weight.data = torch.round(model[0].weight.data / 0.05) * 0.05
        with FakeQuantProbe(_keyed(model), originals) as probe:
            model(torch.randn(4, 16))
        summary = summarize(probe.records)
        self.assertEqual(summary["unhooked"], ["1"], "the weight-only module was reported uncovered")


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
        payload = self._payload(self._page([Combination("a", "0", records), Combination("b", "1", records)]))
        self.assertEqual(sorted(payload["pairs"]), ["a", "b"])
        self.assertEqual(sorted(payload["pairs"]["a"]), ["0"])
        self.assertEqual(sorted(payload["pairs"]["b"]), ["1"])

    def test_the_payload_is_reachable_without_decoding_a_separator(self) -> None:
        """The failure this shape exists to prevent, stated as the property that prevents it.

        The keys used to be a checkpoint and a sample joined by U+241F. Opened as a file that is
        unambiguous; served over HTTP without a charset the page is read as latin-1, the separator
        comes back as three characters, every lookup misses, and a page full of data renders as
        "this combination was not probed". Nesting has no separator to get wrong.
        """
        page = self._page()
        payload = self._payload(page)
        for key in payload["pairs"]:
            self.assertTrue(key.isascii(), f"a non-ascii key would have to survive decoding: {key!r}")
        self.assertIn("charset", page, "the page should also say what it is encoded as")

    def test_the_payload_flags_the_module_nothing_is_attached_to(self) -> None:
        """The alarm is drawn by the script, so what the test can check is what it is drawn from."""
        payload = self._payload(self._page())
        pair = payload["pairs"]["a"]["0"]
        self.assertEqual(pair["summary"]["unhooked"], ["1"])

    def test_histograms_are_kept_only_where_they_will_be_looked_at(self) -> None:
        """All the scalars, few of the histograms -- a page carrying every one would not open."""
        payload = self._payload(self._page(detail=1))
        modules = payload["pairs"]["a"]["0"]["modules"]
        self.assertEqual(len(modules), 2, "every module keeps its scalars")
        self.assertIn("ref", modules[0]["o"], "the worst module keeps its histograms")
        self.assertNotIn("ref", modules[1]["o"], "the rest do not")

    def test_the_modules_are_packed_worst_first(self) -> None:
        errors = [m["o"]["e"] for m in self._payload(self._page())["pairs"]["a"]["0"]["modules"]]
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


class RedrawTest(unittest.TestCase):
    _records = ReportTest._records
    _payload = staticmethod(ReportTest._payload)

    """Measuring and drawing are separate, and only the first one is expensive.

    Every question about how the page should look -- which modules keep histograms, how many, what
    the table shows -- used to be answered by quantizing the model again, because the answer was
    baked in while the measurements were being taken. It costs hours and it re-measures numbers
    that have not changed. So the run writes down everything it measured, and the page is drawn
    from that file as many times as the page needs changing.
    """

    def _measurements(self, combinations=None) -> dict:
        combinations = combinations or [Combination("a", "0", self._records())]
        return json.loads(
            json.dumps(
                build_payload(
                    combinations,
                    checkpoints=[{"id": c.checkpoint, "label": c.checkpoint} for c in combinations],
                    samples=[{"id": c.sample, "label": c.sample} for c in combinations],
                    metadata={"model": "test"},
                )
            )
        )

    def test_what_is_kept_carries_every_histogram(self) -> None:
        """Otherwise a redraw could only ever narrow the selection, never widen it."""
        modules = self._measurements()["pairs"]["a"]["0"]["modules"]
        self.assertTrue(modules)
        for module in modules:
            self.assertIn("ref", module["o"], f"{module['n']} was kept without its histograms")

    def test_a_page_drawn_from_the_file_matches_one_drawn_from_the_records(self) -> None:
        """The file is not a lesser copy: the same page comes out of either side."""
        records = self._records()
        combination = Combination("a", "0", records)
        direct = render_html(
            [combination],
            checkpoints=[{"id": "a", "label": "a"}],
            samples=[{"id": "0", "label": "0"}],
            metadata={"model": "test"},
            detail=1,
        )
        redrawn = render_payload(thin_payload(self._measurements([combination]), detail=1))
        self.assertEqual(redrawn, direct)

    def test_the_selection_can_be_widened_without_measuring_again(self) -> None:
        """The thing this is for: ask for more of the page, pay nothing for it."""
        measurements = self._measurements()
        narrow = self._payload(render_payload(thin_payload(measurements, detail=1)))
        wide = self._payload(render_payload(thin_payload(measurements, detail=99)))
        self.assertNotIn("ref", narrow["pairs"]["a"]["0"]["modules"][1]["o"])
        self.assertIn("ref", wide["pairs"]["a"]["0"]["modules"][1]["o"])

    def test_a_module_can_be_asked_for_by_name_on_a_redraw(self) -> None:
        """What is worst and what an experiment is about are rarely the same modules."""
        payload = self._payload(
            render_payload(thin_payload(self._measurements(), detail=0, detail_match="^1$"))
        )
        modules = {module["n"]: module for module in payload["pairs"]["a"]["0"]["modules"]}
        self.assertIn("ref", modules["1"]["o"], "the named module should have kept its histograms")
        self.assertNotIn("ref", modules["0"]["o"], "and nothing else should have")

    def test_thinning_leaves_every_scalar_alone(self) -> None:
        measurements = self._measurements()
        thinned = thin_payload(measurements, detail=0)
        for name in ("summary", "modules"):
            self.assertEqual(
                len(thinned["pairs"]["a"]["0"][name]), len(measurements["pairs"]["a"]["0"][name])
            )
        for before, after in zip(
            measurements["pairs"]["a"]["0"]["modules"], thinned["pairs"]["a"]["0"]["modules"], strict=True
        ):
            self.assertEqual(after["n"], before["n"])
            self.assertEqual(after["o"]["e"], before["o"]["e"])

    def test_thinning_does_not_reach_back_into_what_was_kept(self) -> None:
        """The file is redrawn from more than once, so a redraw must not consume it."""
        measurements = self._measurements()
        render_payload(thin_payload(measurements, detail=0))
        self.assertIn("ref", measurements["pairs"]["a"]["0"]["modules"][0]["o"])


class SmoothingIsNotQuantizationTest(unittest.TestCase):
    """Smoothing applied as a hook is part of the module, not an approximation of it.

    When it cannot be folded into the preceding operator the weight is scaled up by ``s`` and a
    hook divides the input by ``s``. Reading that hook as quantization costs twice: it is named
    as one in the inventory, and it is silenced for the reference forward -- which then computes
    ``(W diag(s)) x`` instead of ``W x`` and reports the modules with the largest scales as the
    ones that lost the most. The real ones, on the model this was found on, were the projections
    after a SwiGLU, where ``s`` is largest.
    """

    def setUp(self) -> None:
        from deepcompressor.utils.hooks.processor import ProcessHook

        torch.manual_seed(11)
        self.scale = torch.linspace(1.0, 40.0, 8)
        self.module = nn.Linear(8, 4, bias=False)
        self.plain = self.module.weight.data.clone()
        # The pair: the weight carries the scale, the hook takes it back out.
        self.module.weight.data = self.plain * self.scale
        ProcessHook(_ScaleDown(self.scale), is_output=False).register(self.module)
        self.orig = {"m.weight": self.module.weight.data.clone()}
        self.inputs = torch.randn(4, 8)
        self.ProcessHook = ProcessHook

    def _probe(self):
        with FakeQuantProbe([("k", "m", self.module)], self.orig) as probe:
            self.module(self.inputs)
        return probe.records["m"]

    def test_it_is_not_called_a_quantizer(self) -> None:
        (info,) = describe_hooks(self.module)
        self.assertFalse(info.quantizing, "smoothing was counted as quantization")
        self.assertNotIn("quantizer", info.kind)

    def test_a_module_with_only_smoothing_shows_no_error(self) -> None:
        """Nothing was approximated, so there is nothing to report."""
        record = self._probe()
        self.assertAlmostEqual(record.output.rel_l2, 0.0, places=6)
        self.assertFalse(record.is_quantized)

    def test_the_scale_is_not_charged_to_the_quantizer(self) -> None:
        """With a quantizer on top, the error reported has to be the quantizer's alone."""
        # The grid has to be fine against the input *after* the scale is divided out -- the last
        # channels come out around 0.025, and a coarser grid would flatten them and be measured
        # doing it, which is the quantizer working rather than the scale leaking.
        self.ProcessHook(_RoundToStep(0.001), is_output=False).register(self.module)
        record = self._probe()
        self.assertLess(
            record.output.rel_l2,
            0.1,
            "the smoothing scale is being reported as quantization error",
        )
        self.assertLess(record.input.rel_l2, 0.1, "the input row is charged for the smoothing")
        self.assertGreater(record.output.rel_l2, 0.0, "the quantizer did nothing, so nothing was measured")

    def test_without_the_fix_the_error_would_be_enormous(self) -> None:
        """What the bug looked like, stated as the number that gave it away.

        Silencing the scale hook leaves the reference computing the scaled weight against the
        raw input. This is the same comparison the probe used to make, and it reads as the
        module having lost nearly all of its output.
        """
        reference = torch.nn.functional.linear(self.inputs, self.plain * self.scale)
        actual = torch.nn.functional.linear(self.inputs / self.scale, self.plain * self.scale)
        rel = (actual - reference).norm() / reference.norm()
        self.assertGreater(rel.item(), 0.5, "the scale has to matter for this test to mean anything")


class NothingHappenedTest(unittest.TestCase):
    """A module quantization never touched should be the quietest thing on the page.

    ``Distribution.of`` gives a constant tensor an invented range so that nothing downstream has
    to special-case it. The drawing does have to: an all-zero error otherwise arrives as every
    element in one bin, which normalises to a full-height bar, and its invented half-unit joins
    the shared axis and pushes the real data into a corner. The module that was left alone ends
    up looking like the alarming one.
    """

    def _packed(self, quantized: torch.Tensor, reference: torch.Tensor) -> dict:
        from deepcompressor.nn.probe_report import _pack_comparison

        return _pack_comparison(Comparison.of(quantized, reference), histograms=True)

    def test_an_untouched_tensor_is_marked_rather_than_binned(self) -> None:
        values = torch.randn(64)
        packed = self._packed(values, values)
        self.assertEqual(packed["e"], 0.0)
        self.assertIn("z", packed["err"], "an all-zero error was packed as if it were a distribution")
        self.assertEqual(packed["err"]["z"], 0.0)

    def test_the_values_beside_it_are_left_alone(self) -> None:
        """Only the degenerate side is marked; the reference is real data and keeps its range."""
        values = torch.randn(64)
        packed = self._packed(values, values)
        self.assertNotIn("z", packed["ref"])
        self.assertAlmostEqual(packed["ref"]["lo"], values.min().item(), places=5)

    def test_a_real_error_is_not_marked(self) -> None:
        values = torch.randn(64)
        packed = self._packed(torch.round(values / 0.2) * 0.2, values)
        self.assertNotIn("z", packed["err"])

    def test_a_constant_tensor_is_marked_on_whichever_side_it_is(self) -> None:
        """A zeroed weight is degenerate on the values side, and for the same reason.

        This one is real: the model this was built for has eight projections fed by new_zeros,
        and their weights and outputs are constant. Neither side is data, so there is nothing to
        take an axis from and the card should stay blank rather than invent one.
        """
        zeros = torch.zeros(64)
        packed = self._packed(zeros, zeros)
        self.assertIn("z", packed["ref"])
        self.assertIn("z", packed["err"])

    def test_the_invented_range_never_reaches_the_axis(self) -> None:
        """The half-unit around a constant is an implementation detail, not a measurement.

        It is what the axis used to read ``[-0.500, 0.500]`` from on a weight whose values only
        span a tenth of that.
        """
        values = torch.randn(64) * 0.05
        packed = self._packed(values, values)
        self.assertEqual(packed["err"]["lo"], -0.5)
        self.assertIn("z", packed["err"], "without the mark the drawing cannot tell this range is invented")


class JointFigureTest(unittest.TestCase):
    """Two quantizers can be equally wrong and wrong in unrelated ways.

    ``rel_l2`` is one number and the marginal error histogram is close to the same number drawn
    out; neither says whether the error is spread evenly over the values or piled onto the few
    largest ones. That is the difference between a quantizer working as designed and a quantizer
    clipping, and it only appears against the values.
    """

    SIZE = 8192

    def setUp(self) -> None:
        torch.manual_seed(4)
        self.values = torch.randn(self.SIZE)

    @staticmethod
    def _widths(comparison, support: float = 0.01) -> list[float]:
        """The band's width in each column that carries enough values to have one.

        A column holding two of eight thousand samples has a tenth and a ninetieth percentile
        that are the same number, and a width of zero there says nothing about the quantizer --
        it says the tail of a normal distribution is thin. The drawing has the same problem and
        the same answer.
        """
        joint = comparison.joint
        floor = sum(joint.counts) * support
        return [
            high - low
            for low, high, count in zip(joint.low, joint.high, joint.counts, strict=True)
            if count >= floor
        ]

    def _matched_pair(self):
        """A clipped tensor and an evenly noised one with the same error norm."""
        clipped = self.values.clamp(-1.2, 1.2)
        error_norm = (clipped - self.values).norm()
        noise = torch.randn(self.SIZE)
        noise = noise * (error_norm / noise.norm())
        return Comparison.of(clipped, self.values), Comparison.of(self.values + noise, self.values)

    def test_the_two_failures_report_the_same_number(self) -> None:
        """The premise: the scalar cannot be what tells them apart."""
        clipping, spread = self._matched_pair()
        self.assertAlmostEqual(clipping.rel_l2, spread.rel_l2, places=5)

    def test_clipping_opens_outwards_and_even_noise_does_not(self) -> None:
        """The shape the two make. Clipping is quiet in the middle and grows at both ends."""
        clipping, spread = self._matched_pair()
        for comparison, name in ((clipping, "clipping"), (spread, "even noise")):
            widths = self._widths(comparison)
            middle = widths[len(widths) // 2]
            edges = max(widths[0], widths[-1])
            with self.subTest(name):
                if name == "clipping":
                    self.assertGreater(edges, middle * 10, "clipping should widen towards the edges")
                else:
                    self.assertLess(edges, middle * 3, "even noise should be about as wide everywhere")

    def test_a_working_quantizer_is_a_band_of_constant_width(self) -> None:
        """Rounding onto a grid bounds the error by half a step, whatever the value."""
        step = 0.25
        comparison = Comparison.of(torch.round(self.values / step) * step, self.values)
        self.assertLessEqual(comparison.max_abs, step / 2 + 1e-6)
        widths = self._widths(comparison)
        self.assertLess(max(widths) - min(widths), step / 5, f"not constant: {min(widths)}..{max(widths)}")

    def test_a_collapsed_tensor_runs_along_the_diagonal(self) -> None:
        """Values quantized to zero make an error of exactly minus the value.

        Its marginal error histogram is the mirror of the values, which on a symmetric tensor is
        the values again -- it looks like the tensor rather than like a fault.
        """
        comparison = Comparison.of(torch.zeros_like(self.values), self.values)
        joint = comparison.joint
        step = (joint.upper - joint.lower) / joint.bins
        for index, (middle, count) in enumerate(zip(joint.middle, joint.counts, strict=True)):
            if count:
                value = joint.lower + (index + 0.5) * step
                self.assertAlmostEqual(middle, -value, delta=step)

    def test_an_empty_column_is_marked_rather_than_drawn_flat(self) -> None:
        """A gap in the values is a gap, not a band of width zero sitting on the axis."""
        values = torch.cat([torch.randn(2048) - 6.0, torch.randn(2048) + 6.0])
        joint = Comparison.of(torch.round(values / 0.25) * 0.25, values).joint
        self.assertIn(0, joint.counts, "this tensor has a hole in the middle and it should show")

    def test_it_costs_a_few_numbers_per_column(self) -> None:
        """Which is why it is a band and not a grid: a grid of this was megabytes of page."""
        joint = Comparison.of(torch.round(self.values / 0.25) * 0.25, self.values).joint
        carried = len(joint.counts) + len(joint.low) + len(joint.middle) + len(joint.high)
        self.assertEqual(carried, joint.bins * 4)


class ChannelFigureTest(unittest.TestCase):
    """A tensor has one scale per channel, so a channel is what succeeds or fails.

    A global figure averages over all of them. The failure that smoothing exists to prevent is a
    few channels out of thousands, which is exactly the shape an average destroys.
    """

    def setUp(self) -> None:
        torch.manual_seed(5)
        self.weight = torch.randn(64, 128)

    def _channels(self, quantized) -> list[float]:
        return Comparison.of(quantized, self.weight, channels_dim=0).channels

    def test_a_few_ruined_channels_show_as_a_spike(self) -> None:
        quantized = self.weight.clone()
        quantized[:3] = 0.0
        channels = self._channels(quantized)
        self.assertAlmostEqual(channels[0], 1.0, places=5)
        self.assertLess(channels[len(channels) // 2], 1e-6, "only three channels were touched")

    def test_even_damage_shows_as_a_flat_line(self) -> None:
        channels = self._channels(self.weight * 0.9)
        self.assertAlmostEqual(max(channels), min(channels), delta=0.05)

    def test_the_worst_channel_survives_the_thinning(self) -> None:
        """Thinned by picking points, not by averaging, so the left end is still the worst one."""
        quantized = self.weight.clone()
        quantized[7] = 0.0
        self.assertAlmostEqual(self._channels(quantized)[0], 1.0, places=5)

    def test_a_channel_of_zeros_is_not_an_error(self) -> None:
        """Nothing to get wrong, and a division by its norm would say otherwise."""
        weight = self.weight.clone()
        weight[0] = 0.0
        channels = Comparison.of(weight.clone(), weight, channels_dim=0).channels
        self.assertEqual(max(channels), 0.0)

    def test_it_is_ordered_worst_first(self) -> None:
        quantized = self.weight + torch.randn_like(self.weight) * 0.1
        channels = self._channels(quantized)
        self.assertEqual(channels, sorted(channels, reverse=True))


class ThinningTest(unittest.TestCase):
    """A module without a card carries four numbers, whatever figures exist.

    The rule used to be a list of figures to remove, which is a rule that fails silently every
    time a figure is added: the new one is kept for every module in the model, and the page grows
    by megabytes that nothing draws.
    """

    def _payload(self, count: int = 40) -> dict:
        modules = [
            {
                "n": f"block.{index}",
                "w": {"e": 0.1, "db": 20.0, "cos": 0.99, "mx": 0.5, "ref": {"c": [1]}, "err": {"c": [1]},
                      "j": {"c": [1]}, "ch": [0.1], "something_added_later": [1, 2, 3]},
            }
            for index in range(count)
        ]
        return {"metadata": {}, "checkpoints": [], "samples": [], "pairs": {"a": {"0": {"modules": modules}}}}

    def _thinned(self, **kwargs) -> list[dict]:
        from deepcompressor.nn.probe_report import thin_payload

        return thin_payload(self._payload(), **kwargs)["pairs"]["a"]["0"]["modules"]

    def test_a_module_without_a_card_keeps_only_its_scalars(self) -> None:
        self.assertEqual(sorted(self._thinned(detail=4)[10]["w"]), ["cos", "db", "e", "mx"])

    def test_a_figure_nobody_thought_of_is_dropped_too(self) -> None:
        """The point of stating the rule as what to keep."""
        self.assertNotIn("something_added_later", self._thinned(detail=4)[10]["w"])

    def test_the_ones_with_cards_keep_everything(self) -> None:
        kept = self._thinned(detail=4)[0]["w"]
        for field in ("ref", "err", "j", "ch", "something_added_later"):
            self.assertIn(field, kept)

    def test_a_named_module_keeps_its_figures_wherever_it_ranks(self) -> None:
        kept = self._thinned(detail=1, detail_match=r"block\.37$")[37]["w"]
        self.assertIn("j", kept)


if __name__ == "__main__":
    unittest.main()
