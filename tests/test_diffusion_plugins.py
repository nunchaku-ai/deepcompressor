# -*- coding: utf-8 -*-

import dataclasses
import unittest
import subprocess
import sys

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.dataset.collect.calib import CollectConfig
from deepcompressor.app.diffusion.models import (
    DiffusionModelPlugin,
    ModelPluginRegistry,
    model_plugin_registry,
)
from deepcompressor.app.diffusion.pipeline.config import DiffusionPipelineConfig
from deepcompressor.app.diffusion.models.boogu_calib import BooguPadInstructionHook


class _DummyBlock(nn.Module):
    pass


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

    def block_types(self):
        return (_DummyBlock,)

    def struct_factory(self, kind):
        return {"model": nn.Identity}.get(kind)


class DiffusionPluginTest(unittest.TestCase):
    def test_registry_matches_patterns_and_rejects_duplicate_patterns(self) -> None:
        registry = ModelPluginRegistry()
        plugin = registry.register(_DummyPlugin)

        self.assertIs(registry.get("unit-plugin-model"), plugin)
        self.assertEqual(registry.model_types(), (nn.Linear,))
        self.assertIs(registry.find_block(_DummyBlock()), plugin)
        self.assertIs(plugin.struct_factory("model"), nn.Identity)
        self.assertIsNone(plugin.struct_factory("attention"))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(_DummyPlugin)

    def test_builtin_registry_selects_model_families(self) -> None:
        self.assertEqual(type(model_plugin_registry.get("flux.1-dev")).__name__, "FluxPlugin")
        self.assertEqual(type(model_plugin_registry.get("qwenimage")).__name__, "QwenImagePlugin")
        self.assertEqual(
            type(model_plugin_registry.get("flux2-klein-9b-distilled")).__name__,
            "Flux2KleinPlugin",
        )
        klein = model_plugin_registry.get("flux2-klein")
        self.assertEqual(
            klein.automatic_graph_spec_path(DiffusionPipelineConfig(name="flux2-klein-distilled")),
            "configs/graph/flux2-klein.graph.yaml",
        )
        self.assertEqual(
            klein.automatic_graph_spec_path(DiffusionPipelineConfig(name="flux2-klein-9b")),
            "configs/graph/flux2-klein-9b.graph.yaml",
        )
        self.assertEqual(
            klein.automatic_graph_spec_path(DiffusionPipelineConfig(name="flux2-klein-9b-distilled")),
            "",
        )
        sgfr = model_plugin_registry.get("flux2-klein-9b-distilled-sgfr")
        self.assertEqual(type(sgfr).__name__, "SgfrPlugin")
        sgfr_config = DiffusionPipelineConfig(name="flux2-klein-9b-distilled-sgfr")
        self.assertEqual(len(sgfr.cache_identity(sgfr_config)), 16)
        boogu = model_plugin_registry.get("boogu-image-0.1-edit-turbo")
        self.assertTrue(boogu.automatic_graph_transforms)
        self.assertTrue(boogu.export_spec.flat_modules)
        zimage = model_plugin_registry.get("z-image-dry-run")
        self.assertEqual(type(zimage).__name__, "ZImagePlugin")
        self.assertEqual(zimage.model_types()[0]._repeated_blocks, ["ZImageTransformerBlock"])

    def test_selecting_boogu_plugin_does_not_import_optional_repository(self) -> None:
        code = """
import sys
from deepcompressor.app.diffusion.models import model_plugin_registry
plugin = model_plugin_registry.get('boogu-image-0.1-edit-turbo')
assert type(plugin).__name__ == 'BooguPlugin'
assert not any(name == 'boogu' or name.startswith('boogu.') for name in sys.modules)
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_selecting_sgfr_plugin_does_not_import_optional_pipeline(self) -> None:
        code = """
import sys
from deepcompressor.app.diffusion.models import model_plugin_registry
plugin = model_plugin_registry.get('flux2-klein-9b-distilled-sgfr')
assert type(plugin).__name__ == 'SgfrPlugin'
assert 'sgfr_glass_removal_pipeline' not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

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

    def test_shared_collection_config_holds_only_what_every_model_uses(self) -> None:
        shared = {field.name for field in dataclasses.fields(CollectConfig)}

        self.assertEqual(
            shared,
            {"root", "dataset_name", "data_path", "num_samples", "steps", "guidance_scale"},
        )

    def test_a_model_declares_the_collection_options_only_it_has(self) -> None:
        declared = dict(model_plugin_registry.collect_options_classes())

        self.assertEqual(
            {field.name for field in dataclasses.fields(declared["boogu"])},
            {
                "repo_root",
                "images_path",
                "model_path",
                "local_files_only",
                "instruction_sequence_length",
                "max_input_image_pixels",
                "max_input_image_side_length",
                "seed",
            },
        )
        self.assertEqual(
            {field.name for field in dataclasses.fields(declared["sgfr"])},
            {"model_root", "klein_cache_dir", "classifier", "mask_fusion", "merge_lora"},
        )
        self.assertNotIn("dit", declared)

    def test_every_declared_option_scope_can_be_parsed_alongside_the_others(self) -> None:
        parser = DiffusionPtqRunConfig.get_parser()
        parser.add_config(CollectConfig, scope="collect", prefix="collect")

        for scope, options_class in model_plugin_registry.collect_options_classes():
            parser.add_config(options_class, scope=f"collect_{scope}", prefix=f"collect_{scope}")

    def test_two_models_cannot_claim_one_option_scope(self) -> None:
        def declare(pattern, options_class):
            class _ClashPlugin(_DummyPlugin):
                names = (pattern,)

                def collect_options_class(self):
                    return options_class

            return _ClashPlugin

        registry = ModelPluginRegistry()
        registry.load_builtins = lambda: None
        registry.register(declare("unit-first-*", CollectConfig))
        registry.register(declare("unit-second-*", DiffusionPipelineConfig))

        with self.assertRaisesRegex(ValueError, "under scope '_clash'"):
            registry.collect_options_classes()

    def test_boogu_instruction_features_are_padded_to_256(self) -> None:
        class InstructionModule(nn.Module):
            def forward(
                self,
                hidden_states,
                instruction_hidden_states,
                instruction_attention_mask,
            ):
                return instruction_hidden_states, instruction_attention_mask

        module = InstructionModule()
        handle = module.register_forward_pre_hook(BooguPadInstructionHook(), with_kwargs=True)
        try:
            features, mask = module(
                torch.ones(1, 3, 2),
                torch.ones(1, 5, 4),
                torch.ones(1, 5),
            )
        finally:
            handle.remove()

        self.assertEqual(features.shape, (1, 256, 4))
        self.assertEqual(mask.shape, (1, 256))
        self.assertEqual(torch.count_nonzero(features[:, 5:]).item(), 0)
        self.assertEqual(torch.count_nonzero(mask[:, 5:]).item(), 0)


if __name__ == "__main__":
    unittest.main()
