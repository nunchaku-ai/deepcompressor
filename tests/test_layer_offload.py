# -*- coding: utf-8 -*-
"""Streaming the layers must collect exactly what keeping them resident collects."""

import unittest

import torch
import torch.nn as nn

from deepcompressor.data.cache import ModuleForwardInput
from deepcompressor.dataset.action import ConcatCacheAction
from deepcompressor.dataset.cache import BaseCalibCacheLoader
from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.nn.residency import ModuleResidency, module_device, move_module

CUDA = torch.cuda.is_available()
WIDTH, NUM_BLOCKS, NUM_SAMPLES = 8, 3, 4


class _Loader(BaseCalibCacheLoader):
    """The real layer loop, fed by a handful of fixed samples."""

    def __init__(self, samples: list[torch.Tensor]) -> None:
        super().__init__(dataset=list(range(len(samples))), batch_size=1)
        self.samples = samples

    def iter_samples(self, *args, **kwargs):
        for sample in self.samples:
            yield ModuleForwardInput(args=[sample], kwargs={})

    def iter_layer_activations(self, model, *args, **kwargs):
        yield from self._iter_layer_activations(model, *args, **kwargs)


def _build_model(*, with_branch: bool) -> tuple[nn.Module, list[nn.Module]]:
    torch.manual_seed(20260808)
    blocks = []
    for _ in range(NUM_BLOCKS):
        linear = nn.Linear(WIDTH, WIDTH, bias=False)
        block = nn.Sequential(linear)
        if with_branch:
            # The thing a plain `.to` would leave behind.
            LowRankBranch(WIDTH, WIDTH, rank=2, weight=linear.weight.data.clone()).as_hook().register(linear)
        blocks.append(block)
    return nn.Sequential(*blocks), blocks


def _collect(*, offload: bool, with_branch: bool = False) -> dict:
    model, blocks = _build_model(with_branch=with_branch)
    # `move_module` rather than `.to` even for the resident baseline: a plain `.to` would
    # leave a hook-held low-rank branch on the host and the block would not run at all.
    move_module(model, "cpu" if offload else "cuda")
    loader = _Loader([torch.randn(2, WIDTH, generator=torch.Generator().manual_seed(i)) for i in range(NUM_SAMPLES)])
    residency = ModuleResidency("cuda", enabled=offload)

    activations: dict[str, list[torch.Tensor]] = {}
    resident_during_yield: dict[str, list[str]] = {}
    for name, (_layer, cache, _) in loader.iter_layer_activations(
        model,
        action=ConcatCacheAction("cpu"),
        layers=blocks,
        needs_inputs_fn=lambda _n, module: isinstance(module, nn.Linear),
        recomputes=[False] * NUM_BLOCKS,
        use_prev_layer_outputs=[False] + [True] * (NUM_BLOCKS - 1),
        residency=residency,
    ):
        for module_name, io_cache in cache.items():
            activations[module_name] = [tensor.clone() for tensor in io_cache.inputs.front().data]
        resident_during_yield[name] = [module_device(block).type for block in blocks]
    return {
        "activations": activations,
        "resident_during_yield": resident_during_yield,
        "device_after": [module_device(block).type for block in blocks],
        "weights": [block[0].weight.detach().cpu().clone() for block in blocks],
    }


@unittest.skipUnless(CUDA, "needs a device to stream to")
class LayerOffloadTest(unittest.TestCase):
    def test_streaming_collects_the_same_activations(self) -> None:
        resident = _collect(offload=False)
        streamed = _collect(offload=True)

        self.assertEqual(sorted(streamed["activations"]), sorted(resident["activations"]))
        self.assertTrue(streamed["activations"], "no activations were collected at all")
        for name, tensors in resident["activations"].items():
            for index, tensor in enumerate(tensors):
                self.assertTrue(
                    torch.equal(tensor, streamed["activations"][name][index]),
                    f"{name} batch {index} differs between streamed and resident",
                )

    def test_a_low_rank_branch_survives_the_round_trip(self) -> None:
        resident = _collect(offload=False, with_branch=True)
        streamed = _collect(offload=True, with_branch=True)

        for name, tensors in resident["activations"].items():
            for index, tensor in enumerate(tensors):
                self.assertTrue(torch.equal(tensor, streamed["activations"][name][index]), name)

    def test_only_the_visited_layer_is_resident(self) -> None:
        streamed = _collect(offload=True)

        for index, (name, devices) in enumerate(streamed["resident_during_yield"].items()):
            self.assertEqual(devices[index], "cuda", f"{name} was not resident for its own visit")
            self.assertEqual(devices.count("cuda"), 1, f"during {name} the device held {devices.count('cuda')} layers")

    def test_the_model_is_back_on_the_host_afterwards(self) -> None:
        self.assertEqual(_collect(offload=True)["device_after"], ["cpu"] * NUM_BLOCKS)

    def test_without_offload_nothing_moves(self) -> None:
        self.assertEqual(_collect(offload=False)["device_after"], ["cuda"] * NUM_BLOCKS)

    def test_a_weight_changed_during_the_visit_comes_home(self) -> None:
        # This is what quantization does: it replaces the weight while the layer is held.
        model, blocks = _build_model(with_branch=False)
        model.to("cpu")
        loader = _Loader([torch.randn(2, WIDTH) for _ in range(NUM_SAMPLES)])
        for _name, (layer, _cache, _kwargs) in loader.iter_layer_activations(
            model,
            action=ConcatCacheAction("cpu"),
            layers=blocks,
            needs_inputs_fn=lambda _n, module: isinstance(module, nn.Linear),
            recomputes=[False] * NUM_BLOCKS,
            use_prev_layer_outputs=[False] + [True] * (NUM_BLOCKS - 1),
            residency=ModuleResidency("cuda", enabled=True),
        ):
            layer[0].weight.data = torch.zeros_like(layer[0].weight.data)

        for index, block in enumerate(blocks):
            self.assertEqual(module_device(block).type, "cpu")
            self.assertTrue(
                torch.equal(block[0].weight.data, torch.zeros(WIDTH, WIDTH)),
                f"block {index} lost the weight the visit wrote",
            )


if __name__ == "__main__":
    unittest.main()
