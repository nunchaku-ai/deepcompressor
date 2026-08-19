# -*- coding: utf-8 -*-
"""The original-weight snapshot has to survive what activation calibration does to weights."""

import types
import unittest

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.quant.memory import (
    collect_activation_orig_weights,
    get_orig_weight,
    release_layer_orig_weights,
)


def _struct(modules: dict[str, nn.Module]):
    """A stand-in for the model struct, which the snapshot only asks for key modules."""
    return types.SimpleNamespace(
        named_key_modules=lambda: [(f"key{i}", name, m, None, "linear") for i, (name, m) in enumerate(modules.items())]
    )


class SnapshotOnHostTest(unittest.TestCase):
    def _model(self, device="cpu"):
        torch.manual_seed(3)
        modules = {f"block.{i}": nn.Linear(8, 4, bias=False).to(device) for i in range(3)}
        return modules, _struct(modules)

    def test_host_weights_are_named_rather_than_copied(self) -> None:
        """With the blocks streamed they already are the host copy; a second one is waste."""
        modules, struct = self._model("cpu")
        snapshot = collect_activation_orig_weights(struct)
        for name, module in modules.items():
            # detach() hands back a fresh object over the same storage, so what says no copy
            # was made is the storage itself, not the identity of the wrapper.
            self.assertEqual(
                snapshot[f"{name}.weight"].data_ptr(),
                module.weight.data_ptr(),
                "a host weight was copied when it could have been named",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs a device to copy from")
    def test_device_weights_are_still_copied_to_the_host(self) -> None:
        modules, struct = self._model("cuda")
        snapshot = collect_activation_orig_weights(struct)
        for name in modules:
            self.assertEqual(snapshot[f"{name}.weight"].device.type, "cpu")

    def test_the_snapshot_survives_the_swap_calibration_performs(self) -> None:
        """The premise the naming rests on, checked rather than assumed.

        Activation calibration swaps a weight out, evaluates, and swaps it back. It does that
        by rebinding ``weight.data``, which leaves the tensor the snapshot named untouched. A
        path that wrote through the weight instead would corrupt the snapshot silently, and the
        reference would read back as the quantized weight rather than the original.
        """
        modules, struct = self._model("cpu")
        before = {name: module.weight.detach().clone() for name, module in modules.items()}
        snapshot = collect_activation_orig_weights(struct)

        # Exactly what the search does: remember, rebind, evaluate, rebind back.
        remembered = [(module.weight, module.weight.data) for module in modules.values()]
        for module in modules.values():
            module.weight.data = torch.zeros_like(module.weight.data)
        for name in modules:
            self.assertTrue(
                torch.equal(snapshot[f"{name}.weight"], before[name]),
                f"{name} was corrupted while its weight was swapped out",
            )
        for parameter, original in remembered:
            parameter.data = original
        for name, module in modules.items():
            self.assertTrue(torch.equal(module.weight.data, before[name]))

    def test_an_in_place_write_would_be_caught(self) -> None:
        """Guards the premise against a future change from rebinding to writing through."""
        modules, struct = self._model("cpu")
        snapshot = collect_activation_orig_weights(struct)
        first = next(iter(modules.values()))
        original = snapshot["block.0.weight"].clone()
        with torch.no_grad():
            first.weight.data.copy_(torch.zeros_like(first.weight.data))
        self.assertFalse(
            torch.equal(snapshot["block.0.weight"], original),
            "writing through the weight left the named snapshot unchanged, so this test proves nothing",
        )

    def test_a_named_snapshot_is_read_back_on_the_right_device(self) -> None:
        modules, _struct_unused = self._model("cpu")
        struct = _struct(modules)
        snapshot = collect_activation_orig_weights(struct)
        module = modules["block.1"]
        weight, orig = get_orig_weight(snapshot, "block.1", module)
        self.assertIs(weight, module.weight)
        self.assertEqual(orig.device, module.weight.device)
        self.assertTrue(torch.equal(orig, module.weight.detach()))

    def test_releasing_a_layer_drops_its_entries(self) -> None:
        modules, struct = self._model("cpu")
        snapshot = collect_activation_orig_weights(struct)
        layer = _struct({"block.0": modules["block.0"]})
        release_layer_orig_weights(snapshot, layer)
        self.assertNotIn("block.0.weight", snapshot)
        self.assertIn("block.1.weight", snapshot)


if __name__ == "__main__":
    unittest.main()
