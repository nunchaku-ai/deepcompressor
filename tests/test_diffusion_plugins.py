# -*- coding: utf-8 -*-

import unittest

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.models import (
    DiffusionModelPlugin,
    ModelPluginRegistry,
    model_plugin_registry,
)
from deepcompressor.app.diffusion.pipeline.config import DiffusionPipelineConfig


class _DummyPlugin(DiffusionModelPlugin):
    names = ("unit-plugin-*",)
    family = "unit"

    def __init__(self) -> None:
        self.calls = []

    def build_device(self, cfg):
        self.calls.append(("build_device", cfg.name))
        return "cpu"

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        self.calls.append(("build_pipeline", dtype, str(device), apply_patches))
        return nn.Linear(2, 2)

    def model_types(self):
        return (nn.Linear,)


class DiffusionPluginTest(unittest.TestCase):
    def test_registry_matches_patterns_and_rejects_duplicate_patterns(self) -> None:
        registry = ModelPluginRegistry()
        plugin = registry.register(_DummyPlugin)

        self.assertIs(registry.get("unit-plugin-model"), plugin)
        self.assertEqual(registry.model_types(), (nn.Linear,))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(_DummyPlugin)

    def test_builtin_registry_selects_model_families(self) -> None:
        self.assertEqual(type(model_plugin_registry.get("flux.1-dev")).__name__, "FluxPlugin")
        self.assertEqual(type(model_plugin_registry.get("qwenimage")).__name__, "QwenImagePlugin")
        self.assertEqual(
            type(model_plugin_registry.get("flux2-klein-9b-distilled")).__name__,
            "Flux2KleinPlugin",
        )
        self.assertTrue(model_plugin_registry.get("boogu-image-0.1-edit-turbo").automatic_graph_transforms)
        zimage = model_plugin_registry.get("z-image-dry-run")
        self.assertEqual(type(zimage).__name__, "ZImagePlugin")
        self.assertEqual(zimage.model_types()[0]._repeated_blocks, ["ZImageTransformerBlock"])

    def test_pipeline_config_delegates_build_to_plugin(self) -> None:
        plugin = _DummyPlugin()
        model_plugin_registry.register(plugin, overwrite=True)
        config = DiffusionPipelineConfig(name="unit-plugin-model", dtype=torch.float32)

        model = config.build(apply_patches=False)

        self.assertIsInstance(model, nn.Linear)
        self.assertEqual(
            plugin.calls,
            [
                ("build_device", "unit-plugin-model"),
                ("build_pipeline", torch.float32, "cpu", False),
            ],
        )


if __name__ == "__main__":
    unittest.main()
