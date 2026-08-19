# -*- coding: utf-8 -*-
"""Factory binding is first-claim-wins: a plugin naming a core-routed type must not reroute it.

The core registers the UNet families and Transformer2DModel at import time. A plugin that
declares one of those types is naming it for pipeline resolution; if binding rerouted the
type through the DiT tables, an SD plugin would silently break UNet construction -- the bug
this file exists to keep dead. Binding twice must also change nothing, because the registry
rebinds whenever a plugin is registered late.
"""

import unittest

import torch
from diffusers import UNet2DConditionModel

from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.app.diffusion.nn.struct import (
    DiffusionModelStruct,
    DiTStruct,
    UNetStruct,
    register_plugin_struct_factories,
)


class _UNetClaimingPlugin:
    """The smallest thing register_plugin_struct_factories accepts, claiming a UNet."""

    def model_types(self):
        return (UNet2DConditionModel,)

    def pipeline_types(self):
        return ()

    def block_types(self):
        return ()

    def attention_types(self):
        return ()

    def feed_forward_types(self):
        return ()


def _tiny_unet() -> UNet2DConditionModel:
    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        block_out_channels=(8, 16),
        layers_per_block=1,
        norm_num_groups=8,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=16,
        attention_head_dim=2,
    ).eval()


class FirstClaimWinsTest(unittest.TestCase):
    def setUp(self) -> None:
        model_plugin_registry.bind_struct_factories()
        self.model_factory = DiffusionModelStruct._factories[UNet2DConditionModel]
        self.dit_had_unet = UNet2DConditionModel in DiTStruct._factories

    def test_core_routing_survives_a_unet_claiming_plugin(self) -> None:
        register_plugin_struct_factories(_UNetClaimingPlugin())
        self.assertIs(DiffusionModelStruct._factories[UNet2DConditionModel], self.model_factory)
        self.assertEqual(UNet2DConditionModel in DiTStruct._factories, self.dit_had_unet)
        struct = DiffusionModelStruct.construct(_tiny_unet())
        self.assertIsInstance(struct, UNetStruct)

    def test_binding_twice_changes_nothing(self) -> None:
        for plugin in model_plugin_registry._plugins:
            register_plugin_struct_factories(plugin)
        snapshot = dict(DiffusionModelStruct._factories)
        for plugin in model_plugin_registry._plugins:
            register_plugin_struct_factories(plugin)
        self.assertEqual(dict(DiffusionModelStruct._factories), snapshot)

    def test_dit_table_not_polluted_with_unet(self) -> None:
        """The sd_unet builtin declares UNet types; the DiT table must not have picked them up."""
        self.assertNotIn(UNet2DConditionModel, DiTStruct._factories)


if __name__ == "__main__":
    unittest.main()
