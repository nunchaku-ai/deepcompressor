# -*- coding: utf-8 -*-

import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path

import torch

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.quant import weight as weight_module
from deepcompressor.app.diffusion.quant.quantizer import DiffusionWeightQuantizer
from deepcompressor.app.diffusion.quant.sharding import gptq_task_parallel_enabled
from deepcompressor.app.diffusion.quant.weight import quantize_diffusion_block_weights
from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache
from deepcompressor.utils.distributed import DistributedRuntime

NUM_MODULES = 5


def _build_quant_config(*, task_parallel: bool):
    parser = DiffusionPtqRunConfig.get_parser()
    config, _ = parser.parse_args(
        [
            "examples/diffusion/configs/model/flux.1-dev.yaml",
            "examples/diffusion/configs/svdquant/int4.yaml",
            "examples/diffusion/configs/svdquant/gptq.yaml",
        ]
    )
    config.quant.wgts.kernel_gptq.task_parallel = task_parallel
    return config.quant


def _build_block(
    *, num_modules: int = NUM_MODULES, in_features: int = 64, out_features: int = 32, num_samples: int = 8
):
    """Build a synthetic block of independent linears with a cached input each."""
    generator = torch.Generator().manual_seed(1234)
    modules, layer_cache, tasks = [], {}, []
    for index in range(num_modules):
        module = torch.nn.Linear(in_features, out_features, bias=False)
        with torch.no_grad():
            module.weight.copy_(torch.randn(out_features, in_features, generator=generator))
        module_name = f"block.linear{index}"
        samples = torch.randn(num_samples, in_features, generator=generator)
        layer_cache[module_name] = IOTensorsCache(
            inputs=TensorsCache(
                OrderedDict(
                    x=TensorCache(
                        data=[samples],
                        channels_dim=1,
                        num_cached=num_samples,
                        num_total=num_samples,
                        num_samples=num_samples,
                    )
                )
            )
        )
        modules.append(module)
        tasks.append(("ffn_up_proj", module_name, module, None, "up_proj"))
    layer = types.SimpleNamespace(name="block", named_key_modules=lambda: list(tasks))
    return layer, modules, layer_cache


def _build_quantizer_state_dict(config, layer) -> dict:
    state = {}
    for module_key, module_name, module, _, _ in layer.named_key_modules():
        quantizer = DiffusionWeightQuantizer(config.wgts, develop_dtype=config.develop_dtype, key=module_key)
        quantizer.calibrate_dynamic_range(module=module, inputs=None, eval_inputs=None, eval_module=module)
        state[module_name] = quantizer.state_dict()
    return state


def _quantize_block(
    *,
    task_parallel: bool,
    dist=None,
    return_with_scale_state_dict: bool = True,
    num_modules: int = NUM_MODULES,
) -> dict:
    config = _build_quant_config(task_parallel=task_parallel)
    layer, modules, layer_cache = _build_block(num_modules=num_modules)
    quantizer_state_dict = _build_quantizer_state_dict(config, layer)
    original = weight_module._quantize_key_module_weight
    owned: list[str] = []

    def counting_quantize(task, *args, **kwargs):
        owned.append(task.name)
        return original(task, *args, **kwargs)

    weight_module._quantize_key_module_weight = counting_quantize
    try:
        scale_state_dict = quantize_diffusion_block_weights(
            layer=layer,
            config=config,
            quantizer_state_dict=quantizer_state_dict,
            layer_cache=layer_cache,
            return_with_scale_state_dict=return_with_scale_state_dict,
            dist=dist,
        )
    finally:
        weight_module._quantize_key_module_weight = original
    return {
        "weights": [module.weight.data.clone() for module in modules],
        "scales": {key: value for key, value in scale_state_dict.items() if isinstance(value, torch.Tensor)},
        "owned": owned,
        "parallel": gptq_task_parallel_enabled(config, dist),
    }


def _parallel_worker(rank: int, world_size: int, rendezvous: str, output_dir: str, options: dict) -> None:
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size
    )
    try:
        runtime = DistributedRuntime(rank=rank, local_rank=rank, world_size=world_size)
        result = _quantize_block(
            task_parallel=True,
            dist=runtime,
            return_with_scale_state_dict=not options.get("asymmetric_save") or rank == 0,
            num_modules=NUM_MODULES + (1 if rank in options.get("extra_module_ranks", ()) else 0),
        )
        torch.save(result, Path(output_dir) / f"result-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


def _spawn(output_dir: str, **options) -> list[dict]:
    # Spawn rather than fork: these tests quantize in the parent too, and forking a process
    # that has already run the linear algebra kernels deadlocks in the child.
    rendezvous = (Path(output_dir) / "rendezvous").as_posix()
    torch.multiprocessing.start_processes(
        _parallel_worker, args=(2, rendezvous, output_dir, options), nprocs=2, join=True, start_method="spawn"
    )
    return [torch.load(Path(output_dir) / f"result-{rank}.pt", weights_only=False) for rank in range(2)]


class GptqTaskParallelTest(unittest.TestCase):
    def test_single_rank_run_quantizes_every_module_itself(self) -> None:
        result = _quantize_block(task_parallel=True, dist=DistributedRuntime())

        self.assertFalse(result["parallel"])
        self.assertEqual(len(result["owned"]), NUM_MODULES)

    def test_two_ranks_reproduce_the_serial_weights_bit_for_bit(self) -> None:
        serial = _quantize_block(task_parallel=False)
        with tempfile.TemporaryDirectory() as dirpath:
            ranks = _spawn(dirpath)

        self.assertEqual(
            sorted(name for rank in ranks for name in rank["owned"]),
            [f"block.linear{index}" for index in range(NUM_MODULES)],
        )
        for rank in ranks:
            self.assertTrue(rank["parallel"])
            self.assertGreater(len(rank["owned"]), 0)
            self.assertLess(len(rank["owned"]), NUM_MODULES)
            for index, weight in enumerate(rank["weights"]):
                self.assertTrue(torch.equal(weight, serial["weights"][index]))
            self.assertEqual(sorted(rank["scales"]), sorted(serial["scales"]))
            for key, value in rank["scales"].items():
                self.assertTrue(torch.equal(value, serial["scales"][key]))

    def test_scales_are_complete_when_only_rank_zero_saves_the_model(self) -> None:
        serial = _quantize_block(task_parallel=False)
        with tempfile.TemporaryDirectory() as dirpath:
            ranks = _spawn(dirpath, asymmetric_save=True)

        self.assertEqual(sorted(ranks[0]["scales"]), sorted(serial["scales"]))
        self.assertEqual(ranks[1]["scales"], {})
        for index, weight in enumerate(ranks[0]["weights"]):
            self.assertTrue(torch.equal(weight, serial["weights"][index]))

    def test_diverging_module_lists_fail_instead_of_hanging(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            with self.assertRaises(Exception) as caught:
                _spawn(dirpath, extra_module_ranks=(1,))

        self.assertIn("disagree on the key modules", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
