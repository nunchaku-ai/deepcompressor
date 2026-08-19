# -*- coding: utf-8 -*-
"""End-to-end struct construction for every supported denoiser family.

Building a small instance of each model and enumerating the modules the quantizer will
visit is the acceptance gate for the plugin refactor: the structural output must stay
identical no matter where the model-specific description physically lives.
"""

import json
import re
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = Path(__file__).with_name("golden") / "struct_key_modules.json"


def _build_flux():
    from diffusers.models import FluxTransformer2DModel

    return FluxTransformer2DModel(
        patch_size=1,
        in_channels=8,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        pooled_projection_dim=8,
        axes_dims_rope=(2, 2, 4),
    )


def _build_sd3():
    from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel

    return SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=4,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        caption_projection_dim=16,
        pooled_projection_dim=8,
        out_channels=4,
    )


def _build_pixart():
    from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel

    return PixArtTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        num_layers=1,
        cross_attention_dim=16,
        sample_size=8,
        patch_size=2,
        caption_channels=16,
    )


def _build_sana():
    from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel

    return SanaTransformer2DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=8,
        num_layers=1,
        num_cross_attention_heads=2,
        cross_attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
        sample_size=8,
        patch_size=2,
    )


def _build_wan():
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

    return WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=1,
    )


def _build_flux2():
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    return Flux2Transformer2DModel(
        patch_size=1,
        in_channels=8,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(2, 2, 4),
    )


def _build_qwenimage():
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel

    return QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=4,
        out_channels=4,
        num_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(4, 2, 2),
    )


def _build_sd_unet():
    from diffusers import UNet2DConditionModel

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
    )


def _build_zimage():
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel

    return ZImageTransformer2DModel(
        in_channels=4,
        dim=32,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=16,
        axes_dims=[4, 6, 6],
        axes_lens=[64, 32, 32],
    )


BUILDERS = {
    "flux": _build_flux,
    "sd3": _build_sd3,
    "pixart": _build_pixart,
    "sana": _build_sana,
    "wan": _build_wan,
    "flux2": _build_flux2,
    "qwenimage": _build_qwenimage,
    "zimage": _build_zimage,
    "sd-unet": _build_sd_unet,
}


def _describe(builder, *, shift: bool) -> dict:
    from deepcompressor.app.diffusion.nn.patch import (
        replace_fused_linear_with_concat_linear,
        replace_up_block_conv_with_concat_conv,
        shift_input_activations,
    )
    from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct

    torch.manual_seed(0)
    model = builder().eval()
    replace_fused_linear_with_concat_linear(model)
    replace_up_block_conv_with_concat_conv(model)
    if shift:
        shift_input_activations(model)
    struct = DiffusionModelStruct.construct(model)
    return {
        "struct_cls": type(struct).__name__,
        "num_blocks": struct.num_blocks,
        "key_modules": [
            [key, name, type(module).__name__, type(parent).__name__, field]
            for key, name, module, parent, field in struct.named_key_modules()
        ],
    }


class DiffusionStructConstructionTest(unittest.TestCase):
    def test_key_modules_match_golden(self) -> None:
        golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        for name, builder in BUILDERS.items():
            for shift in (False, True):
                label = f"{name}+shift" if shift else name
                with self.subTest(model=label):
                    self.assertIn(label, golden)
                    actual = _describe(builder, shift=shift)
                    expected = golden[label]
                    self.assertEqual(expected["struct_cls"], actual["struct_cls"])
                    self.assertEqual(expected["num_blocks"], actual["num_blocks"])
                    self.assertEqual(
                        [tuple(entry) for entry in expected["key_modules"]],
                        [tuple(entry) for entry in actual["key_modules"]],
                    )


class StructVocabularyTest(unittest.TestCase):
    """The shared layers must not name individual models; plugins own that knowledge."""

    MODEL_NAMES = re.compile(
        r"Flux|Boogu|Qwen|Wan(?!t)|Sana|PixArt|Lumina|SD3|Klein|ZImage", re.IGNORECASE
    )

    def _assert_model_agnostic(self, relative: str) -> None:
        path = REPO_ROOT / relative
        offenders = [
            f"{relative}:{number}: {line.strip()}"
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
            if self.MODEL_NAMES.search(line)
        ]
        self.assertEqual([], offenders, "\n".join(offenders))

    def test_struct_module_is_model_agnostic(self) -> None:
        self._assert_model_agnostic("deepcompressor/app/diffusion/nn/struct.py")

    def test_quant_pipeline_is_model_agnostic(self) -> None:
        for name in ("activation.py", "lowrank.py", "smooth.py", "utils.py", "weight.py"):
            with self.subTest(module=name):
                self._assert_model_agnostic(f"deepcompressor/app/diffusion/quant/{name}")

    def test_graph_patches_are_model_agnostic(self) -> None:
        self._assert_model_agnostic("deepcompressor/app/diffusion/nn/patch.py")


if __name__ == "__main__":
    sys.exit(unittest.main())
