# -*- coding: utf-8 -*-

import os
import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import torch

from deepcompressor.app.diffusion.quant.memory import collect_activation_orig_weights
from deepcompressor.app.diffusion.quant.sharding import iter_layer_activations, sample_sharding_enabled
from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache
from deepcompressor.utils.distributed import DistributedRuntime


def _make_layer_cache(samples: torch.Tensor) -> dict[str, IOTensorsCache]:
    return {
        "block.linear": IOTensorsCache(
            inputs=TensorsCache(OrderedDict(x=TensorCache(data=[samples], channels_dim=1, num_cached=len(samples))))
        )
    }


class _StubLoader:
    """Stand-in for the calibration loader that hands out one block of activations."""

    def __init__(self, samples: torch.Tensor, layer_kwargs: dict) -> None:
        self.samples = samples
        self.layer_kwargs = layer_kwargs
        self.dataset = [{"index": index} for index in range(len(samples))]
        self.calls: list[dict] = []

    def iter_layer_activations(self, model, **kwargs):
        self.calls.append(kwargs)
        rank = kwargs.get("sample_rank", 0)
        world_size = kwargs.get("sample_world_size", 1)
        shard = self.samples[rank::world_size]
        yield "block", (model, _make_layer_cache(shard), self.layer_kwargs)


def _make_config(
    loader: _StubLoader, *, sample_sharding: bool, offload_layers: bool = False
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        calib=types.SimpleNamespace(
            build_loader=lambda: loader,
            sample_sharding=sample_sharding,
            offload_layers=offload_layers,
            num_samples=len(loader.samples),
        )
    )


def _consume(config, **kwargs) -> list:
    """Drain the iterator, copying each layer's cache before the iterator recycles it."""
    return [
        (name, [tensor.clone() for tensor in cache["block.linear"].inputs["x"].data])
        for name, (_, cache, _) in iter_layer_activations(
            "model", config, needs_inputs_fn=lambda name, module: True, cache_prefix="test", **kwargs
        )
    ]


def _sharding_worker(rank: int, world_size: int, rendezvous: str, output_dir: str, layer_kwargs_seed: int) -> None:
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size
    )
    try:
        runtime = DistributedRuntime(rank=rank, local_rank=rank, world_size=world_size)
        loader = _StubLoader(
            torch.arange(8, dtype=torch.float32).view(8, 1),
            layer_kwargs={"scale": torch.tensor([float(rank * layer_kwargs_seed)])},
        )
        config = _make_config(loader, sample_sharding=True)
        cache_root = os.path.join(output_dir, f"cache-{rank}")
        os.makedirs(cache_root, exist_ok=True)
        try:
            with mock.patch.dict(os.environ, {"DEEPCOMPRESSOR_TEST_FILE_CACHE_DIR": cache_root}):
                gathered = [
                    torch.cat(data) for _, data in _consume(config, dist=runtime)
                ]
            payload = {"gathered": gathered[0], "sample_rank": loader.calls[0]["sample_rank"]}
        except RuntimeError as error:
            payload = {"error": str(error)}
        torch.save(payload, os.path.join(output_dir, f"result-{rank}.pt"))
    finally:
        torch.distributed.destroy_process_group()


def _orig_weights_worker(rank: int, world_size: int, rendezvous: str, output_dir: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size
    )
    try:
        runtime = DistributedRuntime(rank=rank, local_rank=rank, world_size=world_size)
        module = torch.nn.Linear(4, 3)
        torch.nn.init.constant_(module.weight, 2.5)
        model = types.SimpleNamespace(
            named_key_modules=lambda: [("key", "block.linear", module, None, "linear")]
        )
        cache_root = os.path.join(output_dir, f"cache-{rank}")
        os.makedirs(cache_root, exist_ok=True)
        with mock.patch.dict(os.environ, {"DEEPCOMPRESSOR_ORIG_WEIGHTS_FILE_CACHE_DIR": cache_root}):
            shared = collect_activation_orig_weights(model, dist=runtime)
        torch.save(
            {
                "weight": shared["block.linear.weight"].clone(),
                "leftover": sorted(os.listdir(cache_root)),
            },
            os.path.join(output_dir, f"result-{rank}.pt"),
        )
    finally:
        torch.distributed.destroy_process_group()


def _spawn(worker, output_dir: str, *args) -> list[dict]:
    rendezvous = (Path(output_dir) / f"rendezvous-{worker.__name__}").as_posix()
    torch.multiprocessing.start_processes(
        worker, args=(2, rendezvous, output_dir, *args), nprocs=2, join=True, start_method="spawn"
    )
    return [torch.load(Path(output_dir) / f"result-{rank}.pt", weights_only=False) for rank in range(2)]


class SampleShardingTest(unittest.TestCase):
    def test_single_rank_iteration_does_not_shard(self) -> None:
        loader = _StubLoader(torch.arange(4, dtype=torch.float32).view(4, 1), layer_kwargs={})
        config = _make_config(loader, sample_sharding=True)

        result = _consume(config, dist=DistributedRuntime())

        self.assertNotIn("sample_rank", loader.calls[0])
        self.assertEqual(len(result), 1)
        self.assertTrue(torch.equal(result[0][1][0], loader.samples))

    def test_sharding_is_disabled_without_an_initialized_process_group(self) -> None:
        loader = _StubLoader(torch.zeros(2, 1), layer_kwargs={})
        config = _make_config(loader, sample_sharding=True)

        self.assertFalse(sample_sharding_enabled(config, DistributedRuntime(rank=0, world_size=2)))

    def test_two_ranks_each_recover_the_full_sample_set(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            results = _spawn(_sharding_worker, dirpath, 0)

            self.assertEqual([result["sample_rank"] for result in results], [0, 1])
            for result in results:
                self.assertEqual(
                    sorted(result["gathered"].flatten().tolist()), [float(value) for value in range(8)]
                )
            self.assertTrue(torch.equal(results[0]["gathered"], results[1]["gathered"]))

    def test_two_ranks_reject_diverging_layer_keyword_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            results = _spawn(_sharding_worker, dirpath, 1)

            for result in results:
                self.assertIn("different forward keyword arguments", result["error"])

    def test_shared_original_weights_are_identical_and_leave_no_temporary_files(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            results = _spawn(_orig_weights_worker, dirpath)

            self.assertTrue(torch.equal(results[0]["weight"], results[1]["weight"]))
            self.assertTrue(torch.all(results[0]["weight"] == 2.5))
            self.assertEqual(results[0]["leftover"], [])


if __name__ == "__main__":
    unittest.main()
