# -*- coding: utf-8 -*-

import unittest
from unittest import mock

import torch

from deepcompressor.backend.nunchaku import convert, engine
from deepcompressor.backend.nunchaku.convert import (
    _block_variant_maps,
    _detect_model_type,
    _get_block_variant,
    convert_to_nunchaku_w4x4y16_linear_state_dict,
)
from deepcompressor.backend.nunchaku.specs import (
    BOOGU_EXPORT_SPEC,
    CURRENT_KEYS,
    FLUX1_EXPORT_SPEC,
    FLUX2_EXPORT_SPEC,
    LEGACY_KEYS,
    QWENIMAGE_EXPORT_SPEC,
    WAN2_EXPORT_SPEC,
)


class NunchakuExportSpecTest(unittest.TestCase):
    @staticmethod
    def _identity_convert(weight, scale, bias, smooth, lora, float_point, subscale):
        return weight, scale, bias, smooth, lora, subscale

    def test_flux1_output_policy_preserves_legacy_keys(self) -> None:
        with mock.patch(
            "deepcompressor.backend.nunchaku.engine.convert_to_nunchaku_w4x4y16_linear_weight",
            side_effect=self._identity_convert,
        ):
            converted = convert_to_nunchaku_w4x4y16_linear_state_dict(
                weight=torch.ones(2, 2),
                scale=torch.ones(1),
                smooth=torch.ones(2),
                lora=(torch.ones(1, 2), torch.ones(2, 1)),
            )

        self.assertEqual(
            set(converted),
            {"qweight", "wtscale", "smooth", "smooth_orig", "lora_down", "lora_up"},
        )

    def test_flux2_rename_compat_is_a_policy_not_global_key_rewrite(self) -> None:
        with mock.patch(
            "deepcompressor.backend.nunchaku.engine.convert_to_nunchaku_w4x4y16_linear_weight",
            side_effect=self._identity_convert,
        ):
            converted = convert_to_nunchaku_w4x4y16_linear_state_dict(
                weight=torch.ones(2, 2),
                scale=torch.ones(1),
                smooth=torch.ones(2),
                lora=(torch.ones(1, 2), torch.ones(2, 1)),
                output_policy=FLUX2_EXPORT_SPEC.output_policy,
            )

        self.assertEqual(
            set(converted),
            {"qweight", "wtscale", "smooth", "smooth_orig", "proj_down", "proj_up"},
        )

    def test_flux2_current_policy_emits_current_keys(self) -> None:
        with mock.patch(
            "deepcompressor.backend.nunchaku.engine.convert_to_nunchaku_w4x4y16_linear_weight",
            side_effect=self._identity_convert,
        ):
            converted = convert_to_nunchaku_w4x4y16_linear_state_dict(
                weight=torch.ones(2, 2),
                scale=torch.ones(1),
                smooth=torch.ones(2),
                lora=(torch.ones(1, 2), torch.ones(2, 1)),
                output_policy=CURRENT_KEYS,
            )

        self.assertEqual(
            set(converted),
            {"qweight", "wtscale", "smooth_factor", "smooth_factor_orig", "proj_down", "proj_up"},
        )

    def test_opting_out_of_the_loader_rename_is_answered_by_the_spec(self) -> None:
        self.assertEqual(FLUX2_EXPORT_SPEC.unrenamed_output_policy, CURRENT_KEYS)
        self.assertIsNone(FLUX1_EXPORT_SPEC.unrenamed_output_policy)
        self.assertIsNone(WAN2_EXPORT_SPEC.unrenamed_output_policy)

        with self.assertRaisesRegex(ValueError, "nothing to opt out of"):
            engine._unrenamed_output_policy(WAN2_EXPORT_SPEC)

    def test_legacy_compat_tristate_still_selects_the_same_keys(self) -> None:
        self.assertEqual(convert._block_output_policy(None), LEGACY_KEYS)
        self.assertEqual(convert._block_output_policy(True), FLUX2_EXPORT_SPEC.output_policy)
        self.assertEqual(convert._block_output_policy(False), CURRENT_KEYS)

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

    def test_block_maps_are_generated_from_specs_with_shifted_linear_paths(self) -> None:
        state_dict = {
            "single_transformer_blocks.0.proj_out.linears.1.linear.weight": torch.ones(1),
            "transformer_blocks.0.img_mlp.net.2.linear.weight": torch.ones(1),
            "transformer_blocks.0.txt_mlp.net.2.linear.weight": torch.ones(1),
        }

        flux_maps = _block_variant_maps(
            _get_block_variant(FLUX1_EXPORT_SPEC, "single"),
            state_dict,
            "single_transformer_blocks.0",
        )
        qwen_maps = _block_variant_maps(
            _get_block_variant(QWENIMAGE_EXPORT_SPEC, "double"),
            state_dict,
            "transformer_blocks.0",
        )

        self.assertEqual(flux_maps["local_name_map"]["mlp_fc2"], "proj_out.linears.1.linear")
        self.assertEqual(flux_maps["branch_name_map"]["qkv_proj"], "attn.to_q")
        self.assertEqual(qwen_maps["local_name_map"]["img_mlp.net.2"], "img_mlp.net.2.linear")
        self.assertEqual(qwen_maps["local_name_map"]["txt_mlp.net.2"], "txt_mlp.net.2.linear")

    def test_model_type_detection_uses_ordered_patterns(self) -> None:
        self.assertEqual(_detect_model_type("svdquant_klein_nvfp4"), "flux2")
        self.assertEqual(_detect_model_type("FLUX.1-dev"), "flux")
        self.assertEqual(_detect_model_type("Qwen-Image"), "qwenimage")
        with self.assertRaisesRegex(ValueError, "supported types"):
            _detect_model_type("unknown-model")

    def test_flux2_klein_variants_are_selected_from_declared_sentinels(self) -> None:
        double_state = {
            "transformer_blocks.0.ff.linear_in.weight": torch.ones(1),
            "transformer_blocks.0.ff_context.linear_in.weight": torch.ones(1),
        }
        single_state = {
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj.linears.0.weight": torch.ones(1),
            "single_transformer_blocks.0.attn.to_out.linears.1.weight": torch.ones(1),
        }

        self.assertEqual(
            engine._select_block_variant(
                FLUX2_EXPORT_SPEC, double_state, "transformer_blocks.0"
            ).name,
            "klein_double",
        )
        self.assertEqual(
            engine._select_block_variant(
                FLUX2_EXPORT_SPEC, single_state, "single_transformer_blocks.0"
            ).name,
            "klein_single",
        )

    def test_wan_passthrough_is_applied_by_generic_engine(self) -> None:
        state_dict = {
            "blocks.0.scale_shift_table": torch.tensor([1.0]),
            "outside.weight": torch.tensor([2.0]),
        }
        with mock.patch.object(
            engine,
            "convert_to_nunchaku_transformer_block_state_dict",
            return_value={"converted.weight": torch.tensor([3.0])},
        ):
            converted, other = engine.convert_to_nunchaku_model_state_dicts(
                WAN2_EXPORT_SPEC, state_dict, {}, {}, {}
            )

        self.assertEqual(converted["blocks.0.scale_shift_table"].item(), 1.0)
        self.assertEqual(converted["blocks.0.converted.weight"].item(), 3.0)
        self.assertEqual(set(other), {"outside.weight"})

    def test_shifted_linear_uses_the_full_declared_module_path(self) -> None:
        state_dict = {
            "blocks.0.ffn.net.2.linear.weight": torch.ones(2, 2),
            "blocks.0.ffn.net.2.shift": torch.tensor(0.25),
        }
        converter = mock.Mock(return_value={"qweight": torch.ones(2, 2)})
        with mock.patch.dict(engine.LAYER_CONVERTERS, {"linear": converter}):
            engine.convert_to_nunchaku_transformer_block_state_dict(
                state_dict=state_dict,
                scale_dict={
                    "blocks.0.ffn.net.2.linear.weight.scale.0": torch.ones(1),
                },
                smooth_dict={},
                branch_dict={},
                block_name="blocks.0",
                local_name_map={"ffn.net.2.linear": "ffn.net.2.linear"},
                smooth_name_map={},
                branch_name_map={},
                convert_map={"ffn.net.2.linear": "linear"},
            )

        self.assertEqual(converter.call_args.kwargs["shift"].item(), 0.25)


if __name__ == "__main__":
    unittest.main()
