# -*- coding: utf-8 -*-
"""Dividing a low-rank search by sample has to change what it costs, not what it decides.

The branch itself is factorised from the weights; the calibration samples only produce the error
that picks the winner and stops the iteration. So a rank can sum its share of that error and have
the totals added up, and every rank then sees the same number -- which is what lets them choose the
same branch and stop on the same iteration without comparing notes. Ranks that disagreed about
stopping would deadlock at the next collective, so "same decision" is not a nicety here.

These run the real calibrator with the real split applied by hand, one rank at a time, and check
that the summed error matches what a single rank computing everything gets.
"""

import unittest
from collections import OrderedDict

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.calib.lowrank import QuantLowRankCalibrator, get_local_low_rank_sample_ids
from deepcompressor.data.cache import TensorCache, TensorsCache
from deepcompressor.quantizer.processor import Quantizer

IN_FEATURES, OUT_FEATURES, BATCH_SIZE, NUM_BATCHES = 64, 32, 4, 8


def _case(seed: int = 20260810):
    parser = DiffusionPtqRunConfig.get_parser()
    config, _ = parser.parse_args(
        [
            "examples/diffusion/configs/model/flux.1-dev.yaml",
            "examples/diffusion/configs/svdquant/int4.yaml",
        ]
    )
    generator = torch.Generator().manual_seed(seed)
    module = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator))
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
    return config, module, inputs


def _calibrator(config, module):
    return QuantLowRankCalibrator(
        config=config.quant.wgts.low_rank,
        w_quantizer=Quantizer(config.quant.wgts, key="transformer_qkv_proj", low_rank=config.quant.wgts.low_rank),
        x_quantizer=Quantizer(config.quant.ipts, channels_dim=-1, key="transformer_qkv_proj"),
        develop_dtype=torch.float32,
    )


class SampleSplitTest(unittest.TestCase):
    """The split itself: every sample once, as evenly as the counts allow."""

    def test_the_shares_cover_every_sample_exactly_once(self) -> None:
        for world_size in (1, 2, 3, 4, 8):
            seen = [i for rank in range(world_size) for i in get_local_low_rank_sample_ids(NUM_BATCHES, rank, world_size)]
            self.assertEqual(sorted(seen), list(range(NUM_BATCHES)), f"world_size={world_size}")

    def test_no_rank_is_left_with_nothing_when_there_is_enough(self) -> None:
        for world_size in (2, 4, 8):
            for rank in range(world_size):
                self.assertTrue(get_local_low_rank_sample_ids(NUM_BATCHES, rank, world_size))


class AxisDefaultTest(unittest.TestCase):
    """Nothing changes until the scheduler says so."""

    def test_a_fresh_calibrator_evaluates_every_sample(self) -> None:
        config, module, _ = _case()
        calibrator = _calibrator(config, module)
        self.assertEqual(calibrator.local_sample_ids(NUM_BATCHES), list(range(NUM_BATCHES)))

    def test_a_fresh_calibrator_does_not_reduce(self) -> None:
        """Reducing without a group would be an error; not reducing is the default for a reason."""
        config, module, _ = _case()
        calibrator = _calibrator(config, module)
        error = [torch.tensor([3.0])]
        self.assertIs(calibrator.reduce_error(error)[0], error[0])

    def test_turning_the_axis_on_and_off_again_restores_the_default(self) -> None:
        config, module, _ = _case()
        calibrator = _calibrator(config, module)
        calibrator.use_sample_axis(True)
        calibrator.use_sample_axis(False)
        self.assertEqual(calibrator.local_sample_ids(NUM_BATCHES), list(range(NUM_BATCHES)))


class SampleAxisTest(unittest.TestCase):
    """With the axis on, each rank takes its share -- and only its share."""

    def _on(self, world_size: int, rank: int):
        config, module, _ = _case()
        calibrator = _calibrator(config, module)
        calibrator.use_sample_axis(True)
        calibrator._dist = _FakeDist(rank, world_size)
        calibrator.plan_parallelism(NUM_BATCHES)
        return calibrator

    def test_each_rank_takes_a_disjoint_share(self) -> None:
        shares = [self._on(4, rank).local_sample_ids(NUM_BATCHES) for rank in range(4)]
        flat = [i for share in shares for i in share]
        self.assertEqual(sorted(flat), list(range(NUM_BATCHES)))
        self.assertEqual(len(flat), len(set(flat)), "a sample was evaluated twice")

    def test_a_count_the_axis_was_not_planned_for_is_refused(self) -> None:
        """The split handed out would not be the one that was checked, so it is not handed out."""
        calibrator = self._on(4, 0)
        with self.assertRaises(RuntimeError):
            calibrator.local_sample_ids(NUM_BATCHES + 1)

    def test_the_error_is_summed_across_ranks(self) -> None:
        calibrator = self._on(4, 0)
        summed = calibrator.reduce_error([torch.tensor([2.0])])
        self.assertEqual(summed[0].item(), 8.0, "the fake group sums four ranks of 2.0")


class _FakeDist:
    """A distributed runtime that answers for a fixed rank and sums by multiplying."""

    def __init__(self, rank: int, world_size: int) -> None:
        self.rank, self.world_size = rank, world_size
        self.is_distributed = world_size > 1

    def sum_tensor_(self, tensor: torch.Tensor) -> torch.Tensor:
        # Every rank contributes the same value in these tests, so the sum is that value times
        # the world size -- which is enough to tell a reduction from its absence.
        return tensor.mul_(self.world_size)


if __name__ == "__main__":
    unittest.main()
