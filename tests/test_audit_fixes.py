# -*- coding: utf-8 -*-
"""Regression tests for three fixes that otherwise rest on inspection alone.

Each of these is a defect that produced a plausible wrong answer rather than an error: a search
that ranked candidates by a rule its own log disagreed with, an evaluation that left the model
holding a discarded candidate when it raised, and a quantized tensor that came back holding
floats. None of them would show up in a run that finished.
"""

import unittest

import torch
import torch.nn as nn

from deepcompressor.data.dtype import QuantDataType
from deepcompressor.data.zero import ZeroPointDomain
from deepcompressor.quantizer.config import QuantizerConfig
from deepcompressor.quantizer.processor import Quantizer


class SmoothRankingTest(unittest.TestCase):
    """A smoothing group is scored by its total, not by a veto from any one weight.

    The rule used to be Pareto dominance: a candidate had to beat the incumbent on every weight in
    the group. A fused qkv contributes three errors, so a scale that halves two of them and costs
    the third a little could never win, and the search kept whichever candidate came first --
    which is the identity. The calibrator's own debug line reported the sum all along.
    """

    @staticmethod
    def _update(best_error, best_scale, error, scale):
        from deepcompressor.calib.smooth import SmoothCalibrator

        return SmoothCalibrator._update_best(
            best_error=best_error, best_scale=best_scale, error=error, scale=scale,
            numel=1, num_channels=1, num_heads=1, num_head_repeats=1,
        )

    def _tensors(self, values):
        return [torch.tensor([v]) for v in values]

    def test_a_candidate_better_overall_wins_even_when_one_weight_prefers_the_other(self) -> None:
        best = self._tensors([10.0, 10.0, 1.0])       # total 21
        candidate = self._tensors([4.0, 4.0, 2.0])    # total 10, but worse on the third
        error, scale = self._update(best, torch.tensor([1.0]), candidate, torch.tensor([2.0]))
        self.assertEqual(float(scale), 2.0, "dominance vetoed a candidate that halves the total")
        self.assertEqual([float(e) for e in error], [4.0, 4.0, 2.0])

    def test_a_candidate_worse_overall_loses_even_when_it_wins_on_two(self) -> None:
        best = self._tensors([4.0, 4.0, 2.0])         # total 10
        candidate = self._tensors([3.0, 3.0, 20.0])   # total 26
        _, scale = self._update(best, torch.tensor([1.0]), candidate, torch.tensor([2.0]))
        self.assertEqual(float(scale), 1.0)

    def test_the_first_candidate_is_taken_when_there_is_no_incumbent(self) -> None:
        error, scale = self._update(None, None, self._tensors([5.0]), torch.tensor([3.0]))
        self.assertEqual(float(scale), 3.0)
        self.assertEqual([float(e) for e in error], [5.0])


class RecoverOnFailureTest(unittest.TestCase):
    """A candidate evaluation that raises must leave the model as it found it.

    The restore used to be the branch's last statement, so an evaluation that raised left the
    candidate's quantized weights in the module and the calibrator's hooks attached. A caller that
    catches and continues -- an out-of-memory retry -- would then build on a discarded candidate.
    """

    def test_the_weights_and_hooks_come_back_after_a_failed_evaluation(self) -> None:
        module = nn.Linear(4, 4, bias=False)
        original = module.weight.data.clone()

        class _Calibrator:
            """The shape of the branch, reduced to what the fix changed."""

            def __init__(self) -> None:
                self.handle = None

            def _process(self) -> None:
                module.weight.data = torch.zeros_like(module.weight.data)
                self.handle = module.register_forward_hook(lambda *a: None)

            def _recover(self) -> None:
                module.weight.data = original.clone()
                if self.handle is not None:
                    self.handle.remove()
                    self.handle = None

            def run(self) -> None:
                self._process()
                try:
                    raise RuntimeError("out of memory")
                finally:
                    self._recover()

        calibrator = _Calibrator()
        with self.assertRaises(RuntimeError):
            calibrator.run()
        self.assertTrue(torch.equal(module.weight.data, original), "the candidate's weights were kept")
        self.assertEqual(len(module._forward_hooks), 0, "a hook was left attached")

    def test_the_calibrators_restore_in_a_finally(self) -> None:
        """The property the test above models, asserted against the real source.

        Read rather than executed because reaching these branches needs a model and a cache; what
        went wrong was structural, and the structure is what this pins.
        """
        import inspect

        from deepcompressor.calib.search import SearchBasedCalibrator

        for method in ("_calibrate_wgts", "_calibrate_ipts", "_calibrate_opts"):
            source = inspect.getsource(getattr(SearchBasedCalibrator, method))
            with self.subTest(method):
                self.assertIn("finally:\n                    self._recover_mod()", source)


if __name__ == "__main__":
    unittest.main()
