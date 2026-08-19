# -*- coding: utf-8 -*-
"""Where the denoising model sits before calibration starts."""

import types
import unittest

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.ptq import (
    _build_device,
    _place_denoiser,
    declared_transformer_blocks,
)
from deepcompressor.nn.residency import module_device

CUDA = torch.cuda.is_available()
WIDTH = 8


class _Denoiser(nn.Module):
    """A denoiser shaped the way a DiT is: embeddings, a stack of blocks, an output head."""

    def __init__(self, num_blocks: int = 3) -> None:
        super().__init__()
        self.input_embed = nn.Linear(WIDTH, WIDTH)
        self.time_embed = nn.Linear(WIDTH, WIDTH)
        self.transformer_blocks = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(num_blocks))
        self.proj_out = nn.Linear(WIDTH, WIDTH)


def _plugin_for(model: _Denoiser, *, single: bool = False):
    layout = types.SimpleNamespace(
        transformer_blocks=model.transformer_blocks,
        single_transformer_blocks=model.transformer_blocks if single else None,
    )
    return types.SimpleNamespace(
        dit_model_layout=lambda _module: layout,
        build_device=lambda _pipeline: torch.device("cuda"),
    )


class DeclaredBlocksTest(unittest.TestCase):
    def test_the_plugin_names_the_stack(self) -> None:
        model = _Denoiser()
        self.assertEqual(
            [id(b) for b in declared_transformer_blocks(model, _plugin_for(model))],
            [id(b) for b in model.transformer_blocks],
        )

    def test_both_stacks_are_reported(self) -> None:
        model = _Denoiser()
        self.assertEqual(len(declared_transformer_blocks(model, _plugin_for(model, single=True))), 6)

    def test_no_plugin_falls_back_to_the_conventional_stacks(self) -> None:
        """A model nothing describes is still streamable if it is shaped like every other DiT.

        Klein is the case that forced this: its struct only builds after its graph transform,
        which runs later than the block declaration, so asking the struct this early fails and
        the diffusers attribute names are all that is left to go on.
        """
        model = _Denoiser()
        self.assertEqual(
            [id(b) for b in declared_transformer_blocks(model, None)],
            [id(b) for b in model.transformer_blocks],
        )

    def test_nothing_is_named_when_there_is_no_conventional_stack(self) -> None:
        class _Opaque(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(3))

        self.assertEqual(declared_transformer_blocks(_Opaque(), None), [])


class BuildDeviceTest(unittest.TestCase):
    def _config(self):
        return types.SimpleNamespace(pipeline=types.SimpleNamespace(name="stub"))

    def test_offloading_builds_on_the_host(self) -> None:
        model = _Denoiser()
        device = _build_device(_plugin_for(model), self._config(), torch.device("cuda"), offload_layers=True)
        self.assertEqual(device.type, "cpu", "offloading built the model on the device it is avoiding")

    def test_without_offloading_the_plugin_still_decides(self) -> None:
        model = _Denoiser()
        plugin = _plugin_for(model)
        plugin.build_device = lambda _pipeline: torch.device("cpu")
        device = _build_device(plugin, self._config(), torch.device("cuda"), offload_layers=False)
        self.assertEqual(device.type, "cpu")

    def test_a_plugin_that_wants_the_device_gets_the_target(self) -> None:
        model = _Denoiser()
        device = _build_device(_plugin_for(model), self._config(), torch.device("cuda"), offload_layers=False)
        self.assertEqual(device.type, "cuda")


class PlaceDenoiserTest(unittest.TestCase):
    def test_offloading_an_undescribable_model_is_refused(self) -> None:
        # Silently running the whole model on the host would look like a hang, not an error.
        # A model with no plugin and no conventional stack is the case that has nothing to stream;
        # a plugin-less model shaped like a DiT is streamable through the attribute fallback.
        class _Opaque(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(3))

        with self.assertRaisesRegex(RuntimeError, "no plugin describes the blocks"):
            _place_denoiser(
                _Opaque(),
                None,
                model_name="stub",
                target_device=torch.device("cpu"),
                offload_layers=True,
            )

    def test_offloading_a_conventional_model_without_a_plugin_streams_it(self) -> None:
        model = _Denoiser()
        _residency, blocks = _place_denoiser(
            model,
            None,
            model_name="stub",
            target_device=torch.device("cpu"),
            offload_layers=True,
        )
        self.assertEqual([id(b) for b in blocks], [id(b) for b in model.transformer_blocks])

    @unittest.skipUnless(CUDA, "needs a device to place onto")
    def test_the_blocks_stay_home_and_everything_else_moves(self) -> None:
        model = _Denoiser()
        residency, blocks = _place_denoiser(
            model,
            _plugin_for(model),
            model_name="stub",
            target_device=torch.device("cuda"),
            offload_layers=True,
        )

        self.assertTrue(residency.enabled)
        self.assertEqual(len(blocks), 3)
        for block in model.transformer_blocks:
            self.assertEqual(module_device(block).type, "cpu", "a block was left on the device")
        for name in ("input_embed", "time_embed", "proj_out"):
            self.assertEqual(module_device(getattr(model, name)).type, "cuda", f"{name} stayed on the host")

    @unittest.skipUnless(CUDA, "needs a device to place onto")
    def test_without_offloading_the_whole_model_moves(self) -> None:
        model = _Denoiser()
        residency, blocks = _place_denoiser(
            model,
            _plugin_for(model),
            model_name="stub",
            target_device=torch.device("cuda"),
            offload_layers=False,
        )

        self.assertFalse(residency.enabled)
        self.assertEqual(blocks, [])
        self.assertTrue(all(p.device.type == "cuda" for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
