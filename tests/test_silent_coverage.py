# -*- coding: utf-8 -*-
"""The two ways a module used to end up in full precision without anyone being told."""

import unittest

import torch

from deepcompressor.data.dtype import QuantDataType
from deepcompressor.data.zero import ZeroPointDomain
from deepcompressor.quantizer.config import QuantizerConfig
from deepcompressor.quantizer.processor import Quantizer


class UnmatchedKeyTest(unittest.TestCase):
    """A key that no layer rule reaches is named, because the default it gets is the unsafe one.

    No rule means no decision, no decision means the key appears in no skip list, and a key in no
    skip list is quantized on every axis. The person most likely to meet this is a plugin author
    who read the role table, saw their role was absent, and concluded nothing would touch it.
    """

    #: Two roles the builtin table names, and one it does not.
    KEY_MAP = {"embed": {"input_embed"}, "transformer_proj_in": {"proj_in"}, "some_new_role": {"mod"}}

    def _resolve(self):
        from deepcompressor.app.diffusion.quant.layers import expand_layer_overrides

        return expand_layer_overrides(self.KEY_MAP, (), body_tier="w4a4")

    def test_an_unmatched_key_is_named_in_a_warning(self) -> None:
        with self.assertLogs(level="WARNING") as captured:
            self._resolve()
        message = "\n".join(captured.output)
        self.assertIn("mod", message)
        self.assertIn("every axis", message, "the warning should say what the default actually is")

    def test_the_keys_the_table_covers_are_not_warned_about(self) -> None:
        with self.assertLogs(level="WARNING") as captured:
            self._resolve()
        message = "\n".join(captured.output)
        for covered in ("input_embed", "proj_in"):
            self.assertNotIn(covered, message)

    def test_it_still_returns_the_decisions_it_did_match(self) -> None:
        """A warning, not a refusal: an existing configuration keeps working."""
        with self.assertLogs(level="WARNING"):
            decisions = self._resolve()
        self.assertIn("input_embed", decisions)
        self.assertNotIn("mod", decisions)


class WeightCacheCoverageTest(unittest.TestCase):
    """A loaded weight-quantizer cache that misses a module has to say so.

    The block's task list is built from the names the cache holds, so a module it does not mention
    produces no task, raises nothing, and stays in full precision. A cache written against a
    different structure is exactly the shape that covers most and misses a few.
    """

    class _Group:
        def __init__(self, names):
            self.module_names = names

        def __len__(self):
            return len(self.module_names)

    def _check(self, held, wanted=("a", "b", "c")):
        from unittest.mock import patch

        from deepcompressor.app.diffusion.quant import weight

        with patch.object(weight, "iter_projection_groups", lambda layer: [self._Group(list(wanted))]):
            weight._assert_quantizers_are_covered(object(), {name: {} for name in held})

    def test_a_cache_missing_one_weight_is_refused_by_name(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self._check(held=("a", "c"))
        self.assertIn("b", str(raised.exception))
        self.assertIn("full precision", str(raised.exception))

    def test_a_complete_cache_passes(self) -> None:
        self._check(held=("a", "b", "c"))

    def test_a_block_this_configuration_does_not_quantize_passes(self) -> None:
        """None present is a decision; some present and some missing is a gap."""
        self._check(held=())


class QuantizedTensorTest(unittest.TestCase):
    """``qdata`` holds the codes, not the floats they stand for.

    It used to be a view of the buffer the dequantized tensor is then built in, so asking for both
    returned the dequantized tensor twice -- integral-looking numbers replaced by the floats that
    overwrote them, with nothing raised.
    """

    def _quantize(self, **flags):
        torch.manual_seed(3)
        config = QuantizerConfig(dtype=QuantDataType.from_str("uint4"), zero_point=ZeroPointDomain.PreScale,
                                 group_shapes=((-1, 32),), scale_dtypes=(None,))
        quantizer = Quantizer(config, key="w")
        return quantizer.quantize(torch.randn(8, 64), **flags)

    def test_the_codes_are_integers(self) -> None:
        result = self._quantize(return_with_dequant=True, return_with_quant=True)
        codes = result.qdata
        self.assertTrue(torch.equal(codes, codes.round()), "qdata is not integral")
        self.assertGreaterEqual(float(codes.min()), 0.0)
        self.assertLessEqual(float(codes.max()), 15.0, "uint4 codes outside [0, 15]")

    def test_asking_for_both_gives_the_same_codes_as_asking_for_one(self) -> None:
        """The flag that broke it: the dequantized tensor was built through the same storage."""
        both = self._quantize(return_with_dequant=True, return_with_quant=True)
        alone = self._quantize(return_with_dequant=False, return_with_quant=True)
        self.assertTrue(torch.equal(both.qdata, alone.qdata))

    def test_the_codes_and_the_dequantized_tensor_are_not_the_same_tensor(self) -> None:
        result = self._quantize(return_with_dequant=True, return_with_quant=True)
        self.assertFalse(torch.equal(result.qdata, result.data), "qdata is the dequantized tensor")


if __name__ == "__main__":
    unittest.main()
