# -*- coding: utf-8 -*-
"""The pass that replaces weights has to be able to put them back exactly.

Every other calibration pass produces a setting, and a block that was not kept can be recomputed
from the activations. This one replaces the weights themselves -- there is nothing left to
recompute from -- so its checkpoint holds what it produced, and restoring has to reproduce the
model bit for bit. A restore that was merely close would calibrate every later block against
weights the model will never run with, and nothing downstream would notice.
"""

import types
import unittest

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.quant.weight import _collect_block_weights, _restore_block_weights


def _layer(modules: dict[str, nn.Module]):
    """A stand-in for a block struct, which is asked only for its key modules."""
    return types.SimpleNamespace(
        named_key_modules=lambda: [
            (f"key{i}", name, module, None, "linear") for i, (name, module) in enumerate(modules.items())
        ]
    )


def _block(seed: int = 0):
    torch.manual_seed(seed)
    modules = {f"blocks.0.{name}": nn.Linear(8, 4, bias=False) for name in ("attn", "ffn")}
    return modules, _layer(modules)


class RoundTripTest(unittest.TestCase):
    def test_what_is_kept_restores_exactly(self) -> None:
        modules, layer = _block()
        kept = _collect_block_weights(layer, {"blocks.0.attn.weight": torch.tensor(2.0)})
        before = {name: module.weight.detach().clone() for name, module in modules.items()}
        with torch.no_grad():
            for module in modules.values():
                module.weight.zero_()
        _restore_block_weights(layer, kept)
        for name, module in modules.items():
            self.assertTrue(torch.equal(module.weight.data, before[name]), f"{name} came back changed")

    def test_the_scales_come_back_too(self) -> None:
        _modules, layer = _block()
        scales = {"blocks.0.attn.weight": torch.tensor(2.0)}
        restored = _restore_block_weights(layer, _collect_block_weights(layer, scales))
        self.assertEqual(sorted(restored), sorted(scales))

    def test_what_is_kept_is_on_the_host(self) -> None:
        """A checkpoint that pinned device memory would defeat the point of writing it out."""
        _modules, layer = _block()
        kept = _collect_block_weights(layer, {})
        for tensor in kept["weights"].values():
            self.assertEqual(tensor.device.type, "cpu")

    def test_keeping_a_block_does_not_alias_the_live_weights(self) -> None:
        """Otherwise a later block quantizing in place would rewrite the record of an earlier one."""
        modules, layer = _block()
        kept = _collect_block_weights(layer, {})
        with torch.no_grad():
            for module in modules.values():
                module.weight.zero_()
        for tensor in kept["weights"].values():
            self.assertFalse(torch.equal(tensor, torch.zeros_like(tensor)), "the record followed the weights")


class MismatchTest(unittest.TestCase):
    """A checkpoint against the wrong model is refused, not silently half-applied."""

    def test_a_differently_shaped_weight_is_refused(self) -> None:
        _modules, layer = _block()
        kept = _collect_block_weights(layer, {})
        kept["weights"]["blocks.0.attn"] = torch.zeros(9, 8)
        with self.assertRaises(RuntimeError) as caught:
            _restore_block_weights(layer, kept)
        self.assertIn("not the one it was written for", str(caught.exception))

    def test_a_weight_with_no_module_to_go_to_is_refused(self) -> None:
        """Silently restoring three of four weights is the failure this exists to prevent."""
        _modules, layer = _block()
        kept = _collect_block_weights(layer, {})
        kept["weights"]["blocks.0.gone"] = torch.zeros(4, 8)
        with self.assertRaises(RuntimeError) as caught:
            _restore_block_weights(layer, kept)
        self.assertIn("restored", str(caught.exception))

    def test_a_block_whose_modules_all_match_is_accepted(self) -> None:
        _modules, layer = _block()
        _restore_block_weights(layer, _collect_block_weights(layer, {}))


if __name__ == "__main__":
    unittest.main()
