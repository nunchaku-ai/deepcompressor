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
import unittest.mock

import torch
import torch.nn as nn

import deepcompressor.app.diffusion.quant.weight as weight_pass
from deepcompressor.app.diffusion.quant.weight import (
    _checkpoint_covers,
    _collect_block_weights,
    _restore_block_weights,
    apply_diffusion_weight_quantization,
    calibrate_diffusion_weight_quantizers,
)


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


class _Checkpoint:
    """A stand-in for the real one, which is asked only what it holds and what it should keep."""

    def __init__(self, held: dict[str, dict]) -> None:
        self.held = held
        self.recorded: list[str] = []

    @property
    def completed(self) -> list[str]:
        return sorted(self.held)

    def has(self, name: str) -> bool:
        return name in self.held

    def load(self, name: str) -> dict:
        return self.held[name]

    def load_all(self) -> dict:
        return {}

    def record(self, name: str, payload: dict) -> None:
        self.recorded.append(name)


class _Model:
    """A stand-in for the model struct, asked only for the layers a pass would walk."""

    def __init__(self, layers: dict) -> None:
        self.layers = layers
        self.num_blocks = len(layers)

    def get_named_layers(self, skip_pre_modules: bool = True, skip_post_modules: bool = True) -> dict:
        return self.layers

    def get_prev_module_keys(self) -> list[str]:
        return []

    def get_post_module_keys(self) -> list[str]:
        return []

    def named_key_modules(self):
        """Walked while deciding which inputs a pass needs, before any of them are collected."""
        return []


def _config(needs_calib_data: bool = True, enabled_gptq: bool = True):
    return types.SimpleNamespace(
        wgts=types.SimpleNamespace(
            skips=[], needs_calib_data=needs_calib_data, enabled_gptq=enabled_gptq
        ),
        # The pass reads this to decide whether to replay a block once it has been quantized.
        # Faithful to the real configuration rather than minimal: a stub missing a field the code
        # reads fails as an AttributeError, which says nothing about what the test is for.
        calib=types.SimpleNamespace(replay_quantized=True),
    )


class _Refuse(RuntimeError):
    pass


class ResumeCostTest(unittest.TestCase):
    """Resuming a finished pass should not run the model to discover it has nothing to do.

    Collecting activations means a forward over every block, which is the expensive half of these
    passes. Both of them used to build that iterator before looking at the checkpoint, so a stage
    that a previous run had finished still cost its whole forward -- forty-six blocks of it -- to
    arrive at a loop that skipped every one. On the run this was found in, two of the three stages
    were paying it.
    """

    def setUp(self) -> None:
        self.modules, layer = _block()
        self.layers = {"blocks.0": layer, "blocks.1": layer}
        self.model = _Model(self.layers)
        self.collected: list[str] = []

        def _refuse(*args, **kwargs):
            raise _Refuse("the model was run to collect activations")

        self.patched = unittest.mock.patch.object(weight_pass, "iter_layer_activations", _refuse)
        self.patched.start()
        self.addCleanup(self.patched.stop)

    def _full(self, payload=None) -> "_Checkpoint":
        return _Checkpoint({name: (payload or {}) for name in self.layers})

    def test_a_fully_checkpointed_quantizer_pass_does_not_run_the_model(self) -> None:
        calibrate_diffusion_weight_quantizers(self.model, _config(), {}, checkpoint=self._full())

    def test_a_fully_checkpointed_weight_pass_does_not_run_the_model(self) -> None:
        kept = _collect_block_weights(self.layers["blocks.0"], {})
        apply_diffusion_weight_quantization(self.model, _config(), {}, checkpoint=self._full(kept))

    def test_a_partly_checkpointed_quantizer_pass_still_runs_the_model(self) -> None:
        """The saving is for a finished pass only -- one block short and the forward is needed."""
        partial = _Checkpoint({"blocks.0": {}})
        with self.assertRaises(_Refuse):
            calibrate_diffusion_weight_quantizers(self.model, _config(), {}, checkpoint=partial)

    def test_a_partly_checkpointed_weight_pass_still_runs_the_model(self) -> None:
        partial = _Checkpoint({"blocks.0": _collect_block_weights(self.layers["blocks.0"], {})})
        with self.assertRaises(_Refuse):
            apply_diffusion_weight_quantization(self.model, _config(), {}, checkpoint=partial)

    def test_no_checkpoint_at_all_still_runs_the_model(self) -> None:
        with self.assertRaises(_Refuse):
            calibrate_diffusion_weight_quantizers(self.model, _config(), {}, checkpoint=None)

    def test_the_weights_are_still_restored_when_the_forward_is_skipped(self) -> None:
        """Skipping the collection must not also skip the work, which is putting the weights back."""
        layer = self.layers["blocks.0"]
        kept = _collect_block_weights(layer, {"blocks.0.attn.weight": torch.tensor(2.0)})
        before = {name: module.weight.detach().clone() for name, module in self.modules.items()}
        with torch.no_grad():
            for module in self.modules.values():
                module.weight.zero_()
        scales = apply_diffusion_weight_quantization(
            self.model, _config(), {}, checkpoint=self._full(kept)
        )
        for name, module in self.modules.items():
            self.assertTrue(torch.equal(module.weight.data, before[name]), f"{name} was not restored")
        self.assertIn("blocks.0.attn.weight", scales)


class CoverageTest(unittest.TestCase):
    """What counts as covered, asked by name rather than by counting blocks."""

    def test_every_name_present_is_covered(self) -> None:
        self.assertTrue(_checkpoint_covers(_Checkpoint({"a": {}, "b": {}}), ["a", "b"]))

    def test_one_name_missing_is_not_covered(self) -> None:
        self.assertFalse(_checkpoint_covers(_Checkpoint({"a": {}}), ["a", "b"]))

    def test_no_checkpoint_is_not_covered(self) -> None:
        self.assertFalse(_checkpoint_covers(None, ["a"]))

    def test_extra_names_in_the_checkpoint_do_not_matter(self) -> None:
        """A pass that skips the post-modules leaves their entries behind, and still resumes."""
        self.assertTrue(_checkpoint_covers(_Checkpoint({"a": {}, "b": {}, "post": {}}), ["a", "b"]))


if __name__ == "__main__":
    unittest.main()
