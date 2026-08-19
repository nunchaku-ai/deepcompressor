# -*- coding: utf-8 -*-
"""Recomputing the reference outputs has to cost memory, not correctness.

A search whose objective is the module's output needs the original output of every calibration
sample to compare candidates against. Keeping them all is one tensor per sample held for the whole
search, which on a block that emits eight thousand tokens is gigabytes -- so past a budget the
search recomputes each reference when it needs it instead.

That is a trade of arithmetic for memory and nothing else, which is the only reason it is safe to
make automatically. These tests are what says so: the same search, run either way, has to choose
the same scale. The forward count is what says the streaming path was actually taken rather than
quietly skipped -- without it, an equivalence test passes just as well when nothing happened.
"""

import types
import unittest
import unittest.mock
from collections import OrderedDict

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.calib.search import SearchBasedCalibrator
from deepcompressor.calib.smooth import smooth_linear_modules
from deepcompressor.data.cache import TensorCache, TensorsCache
from deepcompressor.quantizer.processor import Quantizer

IN_FEATURES, OUT_FEATURES, BATCH_SIZE, NUM_BATCHES = 64, 32, 4, 6


class _CountingLinear(nn.Linear):
    """Counts its forwards, which is how the streaming path is told from the keeping one."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.forwards = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forwards += 1
        return super().forward(x)


def _case():
    parser = DiffusionPtqRunConfig.get_parser()
    config, _ = parser.parse_args(
        [
            "examples/diffusion/configs/model/flux.1-dev.yaml",
            "examples/diffusion/configs/svdquant/int4.yaml",
        ]
    )
    generator = torch.Generator().manual_seed(20260809)
    module = _CountingLinear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator))
    # Channels of wildly different magnitude, so which scale wins is a real question and two runs
    # that disagreed about the references would disagree about the answer.
    spread = torch.logspace(-1, 2, IN_FEATURES).view(1, -1)
    data = [torch.randn(BATCH_SIZE, IN_FEATURES, generator=generator) * spread for _ in range(NUM_BATCHES)]
    num_samples = BATCH_SIZE * NUM_BATCHES
    inputs = TensorsCache(
        OrderedDict(
            {
                0: TensorCache(
                    data=data,
                    channels_dim=-1,
                    num_cached=num_samples,
                    num_total=num_samples,
                    num_samples=num_samples,
                )
            }
        )
    )
    key = "transformer_qkv_proj"
    quantizers = (
        Quantizer(config.quant.wgts, key=key, low_rank=config.quant.wgts.low_rank),
        Quantizer(config.quant.ipts, channels_dim=-1, key=key),
    )
    return module, inputs, config.quant.smooth.proj, quantizers


def _search(budget_bytes: int) -> dict:
    module, inputs, smooth_config, (weight_quantizer, input_quantizer) = _case()
    original = SearchBasedCalibrator.REFERENCE_BUDGET_BYTES
    SearchBasedCalibrator.REFERENCE_BUDGET_BYTES = budget_bytes
    try:
        scale = smooth_linear_modules(
            None,
            module,
            scale=None,
            config=smooth_config,
            weight_quantizer=weight_quantizer,
            input_quantizer=input_quantizer,
            inputs=inputs,
            eval_inputs=inputs,
            eval_module=module,
            develop_dtype=torch.float32,
        )
    finally:
        SearchBasedCalibrator.REFERENCE_BUDGET_BYTES = original
    return {"scale": scale, "forwards": module.forwards}


def _decide(budget: int, reference: torch.Tensor, num_samples: int) -> bool:
    """The decision alone. The calibrator is abstract, and the method needs only two fields."""
    stub = types.SimpleNamespace(REFERENCE_BUDGET_BYTES=budget, logger=unittest.mock.MagicMock())
    return SearchBasedCalibrator._reference_set_exceeds_budget(stub, reference, num_samples)


class BudgetTest(unittest.TestCase):
    """The decision itself, in isolation."""

    def test_a_small_reference_set_is_kept(self) -> None:
        self.assertFalse(_decide(4 * 2**30, torch.zeros(1024), 8))

    def test_a_large_reference_set_is_not(self) -> None:
        self.assertTrue(_decide(1 * 2**20, torch.zeros(1024, 1024), 128))

    def test_one_sample_is_never_worth_streaming(self) -> None:
        """With a single sample there is nothing to hold and nothing to save."""
        self.assertFalse(_decide(1, torch.zeros(1024, 1024), 1))

    def test_the_budget_can_be_turned_off(self) -> None:
        self.assertFalse(_decide(0, torch.zeros(1024, 1024), 1024))

    def test_the_threshold_is_the_whole_set_and_not_one_tensor(self) -> None:
        """One reference is small; a hundred of them are not, and that is what is being decided."""
        one = torch.zeros(256, 256)  # 256 KiB
        self.assertFalse(_decide(4 * 2**20, one, 2))
        self.assertTrue(_decide(4 * 2**20, one, 64))


class EquivalenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.kept = _search(budget_bytes=1 << 40)
        self.streamed = _search(budget_bytes=1)

    def test_streaming_was_actually_taken(self) -> None:
        """Otherwise the equivalence below is a statement about one code path run twice."""
        self.assertGreater(
            self.streamed["forwards"],
            self.kept["forwards"],
            "the streamed run did no extra work, so it never recomputed anything",
        )

    def test_both_ways_choose_the_same_scale(self) -> None:
        self.assertTrue(
            torch.equal(self.kept["scale"], self.streamed["scale"]),
            "recomputing the references changed which candidate won",
        )

    def test_keeping_the_references_is_the_cheaper_one(self) -> None:
        """Naming the trade the other way round: memory is bought with arithmetic."""
        self.assertLess(self.kept["forwards"], self.streamed["forwards"])


if __name__ == "__main__":
    unittest.main()
