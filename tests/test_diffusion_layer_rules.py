# -*- coding: utf-8 -*-

import unittest

from deepcompressor.app.diffusion.quant.layers import (
    LayerQuantOverride,
    expand_layer_overrides,
)


class DiffusionLayerRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.key_map = {
            "attn": {"block.attn.q", "block.attn.out"},
            "transformer_norm": {"block.norm"},
            "embed": {"input.embed"},
            "block.attn.q": {"block.attn.q"},
            "block.attn.out": {"block.attn.out"},
            "block.norm": {"block.norm"},
            "input.embed": {"input.embed"},
        }

    def test_builtin_tiers_expand_to_six_decisions(self) -> None:
        decisions = expand_layer_overrides(self.key_map, ())

        self.assertEqual(decisions["block.attn.q"].tier, "w4a4")
        self.assertTrue(decisions["block.attn.q"].smooth)
        self.assertEqual(decisions["block.norm"].tier, "w4a16")
        self.assertTrue(decisions["block.norm"].wgts)
        self.assertFalse(decisions["block.norm"].ipts)
        self.assertEqual(decisions["input.embed"].tier, "bf16")
        self.assertFalse(decisions["input.embed"].gptq)

    def test_later_role_regex_and_fnmatch_rules_override_earlier_rules(self) -> None:
        decisions = expand_layer_overrides(
            self.key_map,
            (
                LayerQuantOverride(match="role:attn", tier="w4a16"),
                LayerQuantOverride(match="re:.*attn\\.q$", tier="bf16"),
                LayerQuantOverride(match="*attn.out", tier="w4a4", smooth=False),
            ),
        )

        self.assertEqual(decisions["block.attn.q"].tier, "bf16")
        self.assertEqual(decisions["block.attn.out"].tier, "w4a4")
        self.assertFalse(decisions["block.attn.out"].smooth)

    def test_class_match_uses_runtime_evidence(self) -> None:
        decisions = expand_layer_overrides(
            self.key_map,
            (LayerQuantOverride(match="class:*Norm", tier="bf16"),),
            include_defaults=False,
            class_names={"block.norm": {"torch.nn.LayerNorm"}},
        )

        self.assertEqual(set(decisions), {"block.norm"})

    def test_invalid_tier_and_role_fail_at_expansion(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown layer quantization tier"):
            expand_layer_overrides(
                self.key_map,
                (LayerQuantOverride(match="*", tier="int3"),),
                include_defaults=False,
            )
        with self.assertRaisesRegex(KeyError, "Unknown layer role"):
            expand_layer_overrides(
                self.key_map,
                (LayerQuantOverride(match="role:missing", tier="bf16"),),
                include_defaults=False,
            )


if __name__ == "__main__":
    unittest.main()
