# -*- coding: utf-8 -*-
"""A loaded branch cache is trusted to be complete, so say so when it is not.

Loading low-rank branch settings takes a fast path that applies them without collecting any
activations. That is only sound while the cache covers every branch the model wants. A cache
written against a different structure -- a graph transform that fused something differently, a
model that has since gained a projection -- covers most of them, and the few it misses fall
through to calibration with nothing to calibrate on.

What reached the user then was ``eval_inputs should not be None when objective is OutputsError``,
raised several frames inside the calibrator. It is true, and it points at the wrong thing: nobody
reading it would go and look at the age of their branch cache.
"""

import unittest
from dataclasses import dataclass

import torch

from deepcompressor.app.diffusion.quant.lowrank import _assert_branches_are_covered


@dataclass
class _Task:
    """Only the name is consulted, which is what the coverage check is about."""

    module_name: str


def _tasks(*names: str) -> list[_Task]:
    return [_Task(name) for name in names]


def _loaded(*names: str) -> dict[str, dict[str, torch.Tensor]]:
    return {name: {"a.weight": torch.zeros(1)} for name in names}


class BranchCoverageTest(unittest.TestCase):
    def test_a_complete_cache_passes(self) -> None:
        _assert_branches_are_covered(_tasks("a", "b"), _loaded("a", "b"), None)

    def test_an_incomplete_cache_is_refused(self) -> None:
        with self.assertRaises(RuntimeError) as caught:
            _assert_branches_are_covered(_tasks("a", "b", "c"), _loaded("a"), None)
        message = str(caught.exception)
        self.assertIn("2 of 3", message)
        self.assertIn("b", message)
        self.assertIn("Regenerate", message)

    def test_the_message_names_the_missing_branches_rather_than_counting_them(self) -> None:
        with self.assertRaises(RuntimeError) as caught:
            _assert_branches_are_covered(_tasks("x.attn", "y.ffn"), _loaded("x.attn"), None)
        self.assertIn("y.ffn", str(caught.exception))

    def test_many_missing_branches_are_summarised_rather_than_listed_whole(self) -> None:
        names = [f"block.{i}" for i in range(20)]
        # One covered, so this is a stale cache rather than an absent one.
        with self.assertRaises(RuntimeError) as caught:
            _assert_branches_are_covered(_tasks("kept", *names), _loaded("kept"), None)
        self.assertIn("and others", str(caught.exception))

    def test_nothing_loaded_is_not_an_incomplete_cache(self) -> None:
        """With no cache at all the run calibrates from scratch, which is a different path."""
        _assert_branches_are_covered(_tasks("a", "b"), {}, None)

    def test_a_layer_cache_means_the_missing_ones_can_be_calibrated(self) -> None:
        """Activations are present, so an uncovered branch is simply work to do, not a problem."""
        _assert_branches_are_covered(_tasks("a", "b"), _loaded("a"), {"a": object()})


if __name__ == "__main__":
    unittest.main()
