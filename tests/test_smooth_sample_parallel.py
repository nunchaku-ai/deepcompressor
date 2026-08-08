# -*- coding: utf-8 -*-
"""Which axis a smoothing grid search divides over the ranks, and that it still agrees."""

import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.calib.smooth import SmoothLinearCalibrator, smooth_linear_modules
from deepcompressor.calib.smooth_parallel import (
    choose_smooth_parallel_axis,
    get_local_smooth_candidate_ids,
    get_local_smooth_sample_ids,
)
from deepcompressor.data.cache import TensorCache, TensorsCache
from deepcompressor.quantizer.processor import Quantizer
from deepcompressor.utils.distributed import DistributedRuntime

# Wide enough for the rank-32 low-rank branch the int4 recipe fits during the search.
IN_FEATURES = 128
OUT_FEATURES = 64
NUM_BATCHES = 8
BATCH_SIZE = 4


class _CountingLinear(nn.Linear):
    """A linear that reports how many times the search ran it.

    The forward count is the whole cost of the search, and unlike wall-clock it is exact on
    a shared machine, so it is what the work-reduction assertions measure.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.forwards = 0

    def forward(self, x):  # noqa: D102
        self.forwards += 1
        return super().forward(x)


def _eval_forwards(axis: str, *, population: int, num_batches: int, rank: int, world_size: int) -> int:
    """What one rank costs: its share of the reference, then its candidates over its batches."""
    if axis == "sample":
        batches = len(get_local_smooth_sample_ids(num_batches, rank, world_size))
        return batches + population * batches
    candidates = len(get_local_smooth_candidate_ids(population, rank, world_size))
    return num_batches + candidates * num_batches


def _build_case(*, task_parallel: bool, num_batches: int = NUM_BATCHES):
    """One linear, its cached inputs, and a smoothing configuration that searches a grid."""
    parser = DiffusionPtqRunConfig.get_parser()
    config, _ = parser.parse_args(
        [
            "examples/diffusion/configs/model/flux.1-dev.yaml",
            "examples/diffusion/configs/svdquant/int4.yaml",
        ]
    )
    smooth_config = config.quant.smooth.proj
    smooth_config.task_parallel = task_parallel

    generator = torch.Generator().manual_seed(20260808)
    module = _CountingLinear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator))
    # Give the channels wildly different magnitudes, so that which scale wins is a real
    # question and a search that saw only some of the batches would answer it differently.
    spread = torch.logspace(-1, 2, IN_FEATURES).view(1, -1)
    data = [torch.randn(BATCH_SIZE, IN_FEATURES, generator=generator) * spread for _ in range(num_batches)]
    num_samples = BATCH_SIZE * num_batches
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
    # Built the way the diffusion smoothing pass builds them, so the search does the same
    # per-candidate work here as it does in a run.
    key = "transformer_qkv_proj"
    quantizers = (
        Quantizer(config.quant.wgts, key=key, low_rank=config.quant.wgts.low_rank),
        Quantizer(config.quant.ipts, channels_dim=-1, key=key),
    )
    return module, inputs, smooth_config, quantizers


def _run_smooth(*, task_parallel: bool, num_batches: int = NUM_BATCHES) -> dict:
    module, inputs, smooth_config, (weight_quantizer, input_quantizer) = _build_case(
        task_parallel=task_parallel, num_batches=num_batches
    )
    observed: dict = {}
    plan, take = SmoothLinearCalibrator.plan_parallelism, SmoothLinearCalibrator.local_sample_ids

    def spy_plan(self, num_eval_batches: int) -> None:
        plan(self, num_eval_batches)
        observed["axis"] = self._parallel_axis
        observed["population"] = self._global_population_size
        observed["searched"] = self.population_size

    def spy_take(self, num_samples: int) -> list[int]:
        ids = take(self, num_samples)
        observed.setdefault("sample_ids", list(ids))
        return ids

    SmoothLinearCalibrator.plan_parallelism = spy_plan
    SmoothLinearCalibrator.local_sample_ids = spy_take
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
        SmoothLinearCalibrator.plan_parallelism = plan
        SmoothLinearCalibrator.local_sample_ids = take
    observed["scale"] = scale
    observed["forwards"] = module.forwards
    return observed


def _worker(rank: int, world_size: int, rendezvous: str, output_dir: str, options: dict) -> None:
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size
    )
    try:
        import deepcompressor.calib.smooth as smooth_module

        # The runtime is read from the environment at construction, which the spawned worker
        # does not go through, so publish this rank's identity the way torchrun would.
        original = smooth_module.get_distributed_runtime
        smooth_module.get_distributed_runtime = lambda **_: DistributedRuntime(
            rank=rank, local_rank=rank, world_size=world_size
        )
        try:
            result = _run_smooth(task_parallel=True, num_batches=options.get("num_batches", NUM_BATCHES))
        finally:
            smooth_module.get_distributed_runtime = original
        torch.save(result, Path(output_dir) / f"result-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


def _spawn(output_dir: str, world_size: int = 2, **options) -> list[dict]:
    # Spawn rather than fork: the parent has already run the quantization kernels, and
    # forking after that deadlocks in the child.
    rendezvous = (Path(output_dir) / "rendezvous").as_posix()
    torch.multiprocessing.start_processes(
        _worker,
        args=(world_size, rendezvous, output_dir, options),
        nprocs=world_size,
        join=True,
        start_method="spawn",
    )
    return [torch.load(Path(output_dir) / f"result-{rank}.pt", weights_only=False) for rank in range(world_size)]


class SmoothParallelAxisTest(unittest.TestCase):
    def test_the_sample_axis_is_taken_when_there_are_batches_to_go_around(self) -> None:
        self.assertEqual(
            choose_smooth_parallel_axis(
                task_parallel=True, world_size=8, population_size=24, num_samples=8, splits_samples=True
            ),
            "sample",
        )

    def test_too_few_batches_falls_back_to_the_candidate_axis(self) -> None:
        # A rank with no batches has no term to contribute to the summed error, so the split
        # that cannot be made evenly is not made at all.
        self.assertEqual(
            choose_smooth_parallel_axis(
                task_parallel=True, world_size=8, population_size=24, num_samples=4, splits_samples=True
            ),
            "candidate",
        )

    def test_an_objective_without_a_sample_axis_falls_back_to_candidates(self) -> None:
        self.assertEqual(
            choose_smooth_parallel_axis(
                task_parallel=True, world_size=2, population_size=24, num_samples=8, splits_samples=False
            ),
            "candidate",
        )

    def test_one_rank_divides_nothing(self) -> None:
        for task_parallel in (True, False):
            with self.subTest(task_parallel=task_parallel):
                self.assertEqual(
                    choose_smooth_parallel_axis(
                        task_parallel=task_parallel,
                        world_size=1,
                        population_size=24,
                        num_samples=8,
                        splits_samples=True,
                    ),
                    "none",
                )

    def test_every_batch_is_evaluated_exactly_once(self) -> None:
        for world_size in (2, 3, 4, 8):
            with self.subTest(world_size=world_size):
                shares = [get_local_smooth_sample_ids(8, rank, world_size) for rank in range(world_size)]
                self.assertEqual(sorted(index for share in shares for index in share), list(range(8)))
                for share in shares:
                    self.assertGreater(len(share), 0)

    def test_the_old_axis_can_be_asked_for_by_name(self) -> None:
        self.assertEqual(
            choose_smooth_parallel_axis(
                task_parallel=True,
                world_size=8,
                population_size=24,
                num_samples=8,
                splits_samples=True,
                override="candidate",
            ),
            "candidate",
        )

    def test_an_override_cannot_invent_an_axis(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown smooth parallel axis"):
            choose_smooth_parallel_axis(
                task_parallel=True,
                world_size=8,
                population_size=24,
                num_samples=8,
                splits_samples=True,
                override="batch",
            )

    def test_an_override_cannot_ask_for_a_split_that_does_not_exist(self) -> None:
        # Naming the sample axis where the objective has none must not produce it.
        self.assertEqual(
            choose_smooth_parallel_axis(
                task_parallel=True,
                world_size=2,
                population_size=24,
                num_samples=8,
                splits_samples=False,
                override="sample",
            ),
            "candidate",
        )

    def test_a_split_that_would_starve_a_rank_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot split 4 calibration batches over 8 ranks"):
            get_local_smooth_sample_ids(4, 0, 8)


class SmoothSampleParallelSearchTest(unittest.TestCase):
    def test_a_single_rank_searches_the_whole_population_over_every_batch(self) -> None:
        result = _run_smooth(task_parallel=True)

        self.assertEqual(result["axis"], "none")
        self.assertEqual(result["searched"], result["population"])
        self.assertEqual(result["sample_ids"], list(range(NUM_BATCHES)))

    def test_two_ranks_split_the_batches_and_agree_with_the_serial_scale(self) -> None:
        serial = _run_smooth(task_parallel=False)
        self.assertGreater(serial["population"], 1, "a degenerate population would not test the search")
        with tempfile.TemporaryDirectory() as dirpath:
            ranks = _spawn(dirpath)

        for rank, result in enumerate(ranks):
            with self.subTest(rank=rank):
                self.assertEqual(result["axis"], "sample")
                # Every rank still scores every candidate; only the batches are divided.
                self.assertEqual(result["searched"], serial["population"])
                self.assertEqual(result["sample_ids"], list(range(rank, NUM_BATCHES, 2)))
                self.assertTrue(
                    torch.equal(result["scale"], serial["scale"]),
                    f"rank {rank} chose a different scale than the serial search",
                )

    def test_the_ranks_cover_the_batches_between_them(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            ranks = _spawn(dirpath)

        self.assertEqual(sorted(index for result in ranks for index in result["sample_ids"]), list(range(NUM_BATCHES)))

    def test_the_sample_axis_costs_each_rank_less_than_the_candidate_axis(self) -> None:
        serial = _run_smooth(task_parallel=False)
        population = serial["population"]
        # Serial pays for the reference once and then every candidate over every batch.
        self.assertEqual(serial["forwards"], NUM_BATCHES + population * NUM_BATCHES)
        with tempfile.TemporaryDirectory() as dirpath:
            ranks = _spawn(dirpath)

        for rank, result in enumerate(ranks):
            with self.subTest(rank=rank):
                self.assertEqual(
                    result["forwards"],
                    _eval_forwards("sample", population=population, num_batches=NUM_BATCHES, rank=rank, world_size=2),
                )
        # A barrier runs at the pace of the slowest rank, so that is what has to come down.
        # Some individual rank can tie: with an odd population the rank that draws the
        # smaller half of the candidates already pays what the sample axis costs.
        self.assertLess(
            max(result["forwards"] for result in ranks),
            max(
                _eval_forwards("candidate", population=population, num_batches=NUM_BATCHES, rank=rank, world_size=2)
                for rank in range(2)
            ),
        )

    def test_only_the_sample_axis_keeps_dividing_as_ranks_are_added(self) -> None:
        # The candidate axis recomputes the whole reference on every rank, so that cost stays
        # put while the rest shrinks -- which is the ceiling this change removes.
        population, batches = 39, 8
        serial = batches + population * batches
        for world_size in (2, 4, 8):
            with self.subTest(world_size=world_size):
                worst = {
                    axis: max(
                        _eval_forwards(
                            axis, population=population, num_batches=batches, rank=rank, world_size=world_size
                        )
                        for rank in range(world_size)
                    )
                    for axis in ("candidate", "sample")
                }
                self.assertLess(worst["sample"], worst["candidate"])
                # The sample axis reaches the ideal division; the candidate axis cannot.
                self.assertEqual(worst["sample"], serial // world_size)
                self.assertGreater(worst["candidate"], serial // world_size)

    def test_too_few_batches_still_searches_and_agrees(self) -> None:
        serial = _run_smooth(task_parallel=False, num_batches=1)
        with tempfile.TemporaryDirectory() as dirpath:
            ranks = _spawn(dirpath, num_batches=1)

        for rank, result in enumerate(ranks):
            with self.subTest(rank=rank):
                self.assertEqual(result["axis"], "candidate")
                self.assertLess(result["searched"], serial["population"])
                self.assertTrue(torch.equal(result["scale"], serial["scale"]))


if __name__ == "__main__":
    unittest.main()
