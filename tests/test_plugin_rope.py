# -*- coding: utf-8 -*-
"""Every plugin whose model rotates q and k has to say so.

``with_rope`` is answered by the plugin, never probed, and the layout defaults to ``False``. A
plugin that forgets it builds an attention config claiming q and k are unrotated, and that claim
reaches the smoothing calibrator. Nothing else in the suite reads the flag, so a plugin could — and
qwenimage did — omit it silently.
"""

import unittest

import torch

from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct


def _qwenimage() -> torch.nn.Module:
    from diffusers.models import QwenImageTransformer2DModel

    torch.manual_seed(0)
    return QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        axes_dims_rope=(4, 6, 6),
    ).eval()


def _flux2_klein() -> torch.nn.Module:
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    torch.manual_seed(0)
    # Dual blocks only. The single-stream block's attention is only describable once `split_output`
    # has replaced its fused projection, and applying the graph spec is not what this test is about.
    return Flux2Transformer2DModel(
        patch_size=1,
        in_channels=8,
        num_layers=1,
        num_single_layers=0,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(2, 2, 4),
    ).eval()


#: Model families that apply a rotary embedding, and how to build a small one.
ROTARY_MODELS = {"qwenimage": _qwenimage, "flux2-klein": _flux2_klein}


class RotaryDeclarationTest(unittest.TestCase):
    def test_a_rotary_model_declares_its_rotation(self) -> None:
        for name, build in ROTARY_MODELS.items():
            with self.subTest(model=name):
                self.assertIsNotNone(model_plugin_registry.maybe_get(name), f"no plugin matches {name}")
                struct = DiffusionModelStruct.construct(build())
                configs = [attn.config for block in struct.block_structs for attn in block.attn_structs]
                self.assertTrue(configs, f"{name} produced no attention structs")
                for config in configs:
                    self.assertTrue(config.with_rope, f"{name} attention reports with_rope=False")

    def test_the_flag_is_declared_rather_than_defaulted(self) -> None:
        # Guards the guard: if the layout ever started defaulting to True the test above would pass
        # for a plugin that still says nothing.
        from deepcompressor.app.diffusion.models.base import AttentionStructLayout

        self.assertFalse(
            AttentionStructLayout.with_rope,
            "with_rope defaults to False, so a plugin that stays silent must fail the test above",
        )


if __name__ == "__main__":
    unittest.main()
