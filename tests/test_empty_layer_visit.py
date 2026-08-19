# -*- coding: utf-8 -*-
"""A layer with nothing to cache is still a layer the visit walks past.

A UNet down block that is all resnet convolutions has no cached module once the
convolutions are kept in full precision -- which is the recipe the SDXL engine can run.
The activation cache used to build its per-layer tables lazily, on the first module that
needed caching, then index them by layer name for every layer; the first all-conv block died
on the lookup. This drives the real iterator over a stack whose middle block caches nothing.
"""

import unittest

import torch
import torch.nn as nn

from deepcompressor.data.cache import ModuleForwardInput
from deepcompressor.dataset.action import ConcatCacheAction
from deepcompressor.dataset.cache import BaseCalibCacheLoader
from deepcompressor.nn.residency import ModuleResidency

WIDTH, NUM_BLOCKS, NUM_SAMPLES = 8, 3, 2


class _Loader(BaseCalibCacheLoader):
    def __init__(self, samples):
        super().__init__(dataset=list(range(len(samples))), batch_size=1)
        self.samples = samples

    def iter_samples(self, *args, **kwargs):
        for sample in self.samples:
            yield ModuleForwardInput(args=[sample], kwargs={})

    def iter_layer_activations(self, model, *args, **kwargs):
        yield from self._iter_layer_activations(model, *args, **kwargs)


class EmptyLayerVisitTest(unittest.TestCase):
    def test_a_layer_that_caches_nothing_is_still_yielded(self) -> None:
        torch.manual_seed(0)
        blocks = [nn.Sequential(nn.Linear(WIDTH, WIDTH, bias=False)) for _ in range(NUM_BLOCKS)]
        # The iterator sends samples to cuda when it exists; the model has to be there too.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = nn.Sequential(*blocks).to(device)
        loader = _Loader([torch.randn(2, WIDTH) for _ in range(NUM_SAMPLES)])
        skipped = blocks[1]

        # Nothing in the middle block wants caching -- the all-conv-block shape.
        def needs_inputs(name: str, module: nn.Module) -> bool:
            return isinstance(module, nn.Linear) and not name.startswith("1.")

        seen = []
        for name, (_layer, cache, _inputs) in loader.iter_layer_activations(
            model,
            action=ConcatCacheAction("cpu"),
            layers=blocks,
            needs_inputs_fn=needs_inputs,
            recomputes=[False] * NUM_BLOCKS,
            use_prev_layer_outputs=[False] + [True] * (NUM_BLOCKS - 1),
            residency=ModuleResidency(device, enabled=False),
        ):
            seen.append((name, len(cache)))

        self.assertEqual([n for n, _ in seen], ["0", "1", "2"])
        self.assertEqual(dict(seen)["1"], 0, "the empty layer is yielded with an empty cache")
        self.assertGreater(dict(seen)["0"], 0)
        self.assertGreater(dict(seen)["2"], 0)


if __name__ == "__main__":
    unittest.main()
