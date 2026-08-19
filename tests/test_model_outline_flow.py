# -*- coding: utf-8 -*-
"""The outline tool's dataflow extraction, which the graph viewer draws."""

import importlib.util
import pathlib
import unittest

import torch
import torch.nn as nn

from deepcompressor.graph.probe import probe_module
from deepcompressor.nn.patch.linear import SplitOutputLinear

_PATH = pathlib.Path(__file__).resolve().parents[1] / "tools" / "diffusion" / "model_outline.py"
_SPEC = importlib.util.spec_from_file_location("model_outline", _PATH)
model_outline = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(model_outline)


class _Block(nn.Module):
    """The shape a `split_output` transform leaves behind.

    `SplitOutputLinear` concatenates its parts back together, and the block splits them straight
    apart again — the attention half one way, the feed-forward half the other.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = SplitOutputLinear(4, [4, 6])
        self.norm_q = nn.LayerNorm(4)
        self.act = nn.SiLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        attention, feed_forward = self.proj(inputs).split((4, 6), dim=-1)
        return self.norm_q(attention).sum() + self.act(feed_forward).sum()


class TestBuildFlow(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _Block().eval()
        self.trace = probe_module(self.model, torch.randn(2, 4))
        self.leaves = {
            "proj.linears.0": {"desc": "Linear", "quant": None},
            "proj.linears.1": {"desc": "Linear", "quant": None},
            "norm_q": {"desc": "LayerNorm", "quant": None},
            "act": {"desc": "SiLU", "quant": None},
        }

    def _flow(self, detailed: bool) -> tuple[dict, dict]:
        flow = model_outline.build_flow(self.trace, "", self.leaves, detailed=detailed)
        labels = {node["id"]: node["label"] for node in flow["nodes"]}
        incoming: dict[str, list[str]] = {}
        for edge in flow["edges"]:
            incoming.setdefault(edge["to"], []).append(labels.get(edge["from"], edge["from"]))
        return labels, incoming

    def test_a_multi_output_split_is_not_dissolved(self) -> None:
        # Folding it away would union its outputs into its input, and the two halves would become
        # one tensor that both consumers appear to read whole.
        for detailed in (False, True):
            with self.subTest(detailed=detailed):
                labels, _ = self._flow(detailed)
                self.assertIn("split", labels.values())
                self.assertIn("cat", labels.values())

    def test_each_half_is_reached_through_the_split(self) -> None:
        # Not merely "the split node exists": each consumer has to hang off it. With the split
        # dissolved both halves attach to whatever produced the whole tensor, and the drawing then
        # claims the attention branch and the feed-forward branch read the same value.
        for detailed in (False, True):
            with self.subTest(detailed=detailed):
                _, incoming = self._flow(detailed)
                for consumer in ("norm_q", "act"):
                    self.assertEqual(incoming.get(consumer), ["split"])

    def test_a_single_output_reshape_is_still_dissolved(self) -> None:
        # The rule is about how many values come out, not about slicing as such: a view carries the
        # whole tensor through and still has no business being drawn.
        labels, _ = self._flow(False)
        self.assertNotIn("view", labels.values())
        self.assertNotIn("contiguous", labels.values())


if __name__ == "__main__":
    unittest.main()
