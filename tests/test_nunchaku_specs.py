# -*- coding: utf-8 -*-

import unittest
from unittest import mock

import torch

from deepcompressor.backend.nunchaku.convert import convert_to_nunchaku_w4x4y16_linear_state_dict
from deepcompressor.backend.nunchaku.specs import (
    BOOGU_EXPORT_SPEC,
    FLUX1_EXPORT_SPEC,
    FLUX2_EXPORT_SPEC,
    QWENIMAGE_EXPORT_SPEC,
)


class NunchakuExportSpecTest(unittest.TestCase):
    @staticmethod
    def _identity_convert(weight, scale, bias, smooth, lora, float_point, subscale):
        return weight, scale, bias, smooth, lora, subscale

    def test_flux1_output_policy_preserves_legacy_keys(self) -> None:
        with mock.patch(
            "deepcompressor.backend.nunchaku.convert.convert_to_nunchaku_w4x4y16_linear_weight",
            side_effect=self._identity_convert,
        ):
            converted = convert_to_nunchaku_w4x4y16_linear_state_dict(
                weight=torch.ones(2, 2),
                scale=torch.ones(1),
                smooth=torch.ones(2),
                lora=(torch.ones(1, 2), torch.ones(2, 1)),
                output_policy=FLUX1_EXPORT_SPEC.output_policy,
            )

        self.assertEqual(
            set(converted),
            {"qweight", "wtscale", "smooth_factor", "smooth_factor_orig", "proj_down", "proj_up"},
        )

    def test_flux2_rename_compat_is_a_policy_not_global_key_rewrite(self) -> None:
        with mock.patch(
            "deepcompressor.backend.nunchaku.convert.convert_to_nunchaku_w4x4y16_linear_weight",
            side_effect=self._identity_convert,
        ):
            converted = convert_to_nunchaku_w4x4y16_linear_state_dict(
                weight=torch.ones(2, 2),
                scale=torch.ones(1),
                smooth=torch.ones(2),
                output_policy=FLUX2_EXPORT_SPEC.output_policy,
            )

        self.assertEqual(set(converted), {"qweight", "wtscale", "smooth", "smooth_orig"})

    def test_flux_spec_declares_double_and_single_block_layers(self) -> None:
        variants = {variant.name: variant for variant in FLUX1_EXPORT_SPEC.block_variants}

        self.assertEqual(set(variants), {"double", "single"})
        self.assertIn("qkv_proj", {layer.output_name for layer in variants["double"].layers})
        self.assertIn("mlp_fc2", {layer.output_name for layer in variants["single"].layers})

    def test_qwen_and_boogu_layouts_are_declarative(self) -> None:
        qwen_layers = {
            layer.output_name: layer
            for layer in QWENIMAGE_EXPORT_SPEC.block_variants[0].layers
        }
        self.assertEqual(
            qwen_layers["attn.to_qkv"].source_names,
            ("attn.to_q", "attn.to_k", "attn.to_v"),
        )
        self.assertEqual(qwen_layers["img_mod.1"].converter, "adanorm_mod")
        self.assertTrue(BOOGU_EXPORT_SPEC.flat_modules)
        self.assertEqual(BOOGU_EXPORT_SPEC.block_variants, ())


if __name__ == "__main__":
    unittest.main()
