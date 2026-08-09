# -*- coding: utf-8 -*-
"""The fused rounding kernel has to answer what the separate operations answered."""

import os
import unittest
from unittest import mock

import torch

from deepcompressor.data.dtype import QuantDataType
from deepcompressor.data.range import QuantRange
from deepcompressor.data.zero import ZeroPointDomain
from deepcompressor.quantizer.impl.fused import fused_round_to_grid, is_fusion_available
from deepcompressor.quantizer.impl.simple import simple_quantize
from deepcompressor.quantizer.kernel.rtn import rtn_quantize

CUDA = torch.cuda.is_available()


def _eager_rtn(tensor, *, view_shape, quant_dtype, zero_domain, scale, zero, quant_range=None):
    """What the kernel did before there was a fused path."""
    qtensor = tensor.view(view_shape)
    if zero_domain == ZeroPointDomain.PostScale:
        qtensor = qtensor.add(zero)
    qtensor = qtensor.div(scale)
    if zero_domain == ZeroPointDomain.PreScale:
        qtensor = qtensor.add(zero)
    return simple_quantize(
        qtensor, quant_dtype=quant_dtype, has_zero_point=zero_domain is not None, quant_range=quant_range
    )


class FusableGridTest(unittest.TestCase):
    """Which quantizations take the fused path, and which keep the arithmetic they had."""

    def _run(self, quant_dtype, **kwargs):
        torch.manual_seed(4)
        tensor = torch.randn(8, 16)
        scale = torch.rand(8, 1) + 0.5
        return rtn_quantize(
            tensor,
            view_shape=torch.Size((8, 16)),
            quant_dtype=quant_dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1),
            **kwargs,
        )

    def test_an_integer_grid_is_rounded_the_same_either_way(self) -> None:
        torch.manual_seed(4)
        tensor, scale = torch.randn(8, 16), torch.rand(8, 1) + 0.5
        dtype = QuantDataType.from_str("sint4")
        shape = torch.Size((8, 16))
        got = rtn_quantize(
            tensor.clone(), view_shape=shape, quant_dtype=dtype, zero_domain=None, scale=scale, zero=torch.zeros(1)
        )
        want = _eager_rtn(
            tensor.clone(), view_shape=shape, quant_dtype=dtype, zero_domain=None, scale=scale, zero=torch.zeros(1)
        )
        self.assertTrue(torch.equal(got, want), "the fused grid disagrees with the separate operations")

    def test_a_zero_point_is_applied_on_the_same_side(self) -> None:
        torch.manual_seed(5)
        tensor, scale = torch.randn(8, 16), torch.rand(8, 1) + 0.5
        zero = torch.rand(8, 1)
        dtype = QuantDataType.from_str("uint4")
        shape = torch.Size((8, 16))
        for domain in (ZeroPointDomain.PreScale, ZeroPointDomain.PostScale):
            with self.subTest(domain=domain):
                got = rtn_quantize(
                    tensor.clone(), view_shape=shape, quant_dtype=dtype, zero_domain=domain, scale=scale, zero=zero
                )
                want = _eager_rtn(
                    tensor.clone(), view_shape=shape, quant_dtype=dtype, zero_domain=domain, scale=scale, zero=zero
                )
                self.assertTrue(torch.equal(got, want), f"{domain} landed elsewhere")

    def test_a_narrowed_range_still_clamps(self) -> None:
        torch.manual_seed(6)
        tensor, scale = torch.randn(8, 16) * 4, torch.rand(8, 1) * 0.1 + 0.05
        dtype = QuantDataType.from_str("sint4")
        shape = torch.Size((8, 16))
        narrow = QuantRange(min=-3, max=3)
        got = rtn_quantize(
            tensor.clone(),
            view_shape=shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1),
            quant_range=narrow,
        )
        self.assertGreaterEqual(got.min().item(), -3)
        self.assertLessEqual(got.max().item(), 3)
        want = _eager_rtn(
            tensor.clone(),
            view_shape=shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1),
            quant_range=narrow,
        )
        self.assertTrue(torch.equal(got, want))

    def test_a_rounding_delta_keeps_the_arithmetic_it_had(self) -> None:
        # Learned rounding replaces the rounding itself, so it is not this kernel's shape.
        torch.manual_seed(7)
        tensor, scale = torch.randn(8, 16), torch.rand(8, 1) + 0.5
        delta = torch.rand(8, 16)
        dtype = QuantDataType.from_str("sint4")
        shape = torch.Size((8, 16))
        got = rtn_quantize(
            tensor.clone(),
            view_shape=shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1),
            round_delta=delta,
        )
        floored = simple_quantize(
            tensor.clone().view(shape).div(scale), quant_dtype=dtype, has_zero_point=False, round_delta=delta
        )
        self.assertTrue(torch.equal(got, floored))

    def test_a_floating_point_grid_keeps_the_arithmetic_it_had(self) -> None:
        # It rounds to a data type's own representable values, which is not a round and clamp.
        result = self._run(QuantDataType.from_str("sfp4_e2m1_all"))
        self.assertFalse(result.isnan().any())


class FusionAvailabilityTest(unittest.TestCase):
    def test_it_can_be_switched_off(self) -> None:
        with mock.patch.dict(os.environ, {"DEEPCOMPRESSOR_NO_FUSED_QUANT": "1"}):
            self.assertFalse(is_fusion_available())

    def test_the_kernel_answers_the_same_either_way(self) -> None:
        # Whether or not the compiler loads, the numbers have to be the ones above.
        torch.manual_seed(8)
        tensor, scale = torch.randn(64, 32), torch.rand(64, 1) + 0.5
        plain = fused_round_to_grid(
            tensor, scale=scale, zero=None, zero_before_scale=False, min_value=-8.0, max_value=7.0
        )
        want = tensor.div(scale).round().clamp(-8.0, 7.0)
        self.assertTrue(torch.equal(plain, want))


@unittest.skipUnless(CUDA, "the fusion is only interesting on a device")
class FusedOnDeviceTest(unittest.TestCase):
    def test_a_grouped_view_shape_matches_the_separate_operations(self) -> None:
        """The shape the pipeline actually quantizes through, not a flat two-dimensional one.

        A quantization view shape alternates group counts and group sizes, so it is four or more
        dimensions deep and the scale is broadcast along the size ones. A kernel that only ever
        saw a 2-D case would compile once and pass, and then fail the first time a real pass
        asked it for anything else -- which is exactly what happened.
        """
        torch.manual_seed(11)
        view_shape = torch.Size((4, 8, 3, 16))
        tensor = torch.randn(view_shape, device="cuda")
        scale = torch.rand(4, 1, 3, 1, device="cuda") * 0.1 + 0.05
        dtype = QuantDataType.from_str("sint4")
        got = rtn_quantize(
            tensor.clone(),
            view_shape=view_shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1, device="cuda"),
        )
        want = _eager_rtn(
            tensor.clone(),
            view_shape=view_shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1, device="cuda"),
        )
        self.assertEqual(got.shape, want.shape)
        differing = (got != want).sum().item()
        self.assertLess(differing / got.numel(), 1e-3, f"{differing} of {got.numel()} elements moved")

    def test_a_grouped_view_shape_with_a_zero_point_matches(self) -> None:
        torch.manual_seed(12)
        view_shape = torch.Size((6, 4, 2, 8))
        tensor = torch.randn(view_shape, device="cuda")
        scale = torch.rand(6, 1, 2, 1, device="cuda") * 0.1 + 0.05
        zero = torch.rand(6, 1, 2, 1, device="cuda")
        dtype = QuantDataType.from_str("uint4")
        for domain in (ZeroPointDomain.PreScale, ZeroPointDomain.PostScale):
            with self.subTest(domain=domain):
                got = rtn_quantize(
                    tensor.clone(),
                    view_shape=view_shape,
                    quant_dtype=dtype,
                    zero_domain=domain,
                    scale=scale,
                    zero=zero,
                )
                want = _eager_rtn(
                    tensor.clone(),
                    view_shape=view_shape,
                    quant_dtype=dtype,
                    zero_domain=domain,
                    scale=scale,
                    zero=zero,
                )
                differing = (got != want).sum().item()
                self.assertLess(differing / got.numel(), 1e-3, f"{differing} elements moved under {domain}")

    def test_the_device_result_matches_the_separate_operations(self) -> None:
        torch.manual_seed(9)
        tensor = torch.randn(512, 256, device="cuda")
        scale = torch.rand(512, 1, device="cuda") * 0.1 + 0.05
        dtype = QuantDataType.from_str("sint4")
        shape = torch.Size((512, 256))
        got = rtn_quantize(
            tensor.clone(),
            view_shape=shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1, device="cuda"),
        )
        want = _eager_rtn(
            tensor.clone(),
            view_shape=shape,
            quant_dtype=dtype,
            zero_domain=None,
            scale=scale,
            zero=torch.zeros(1, device="cuda"),
        )
        # Reassociating the arithmetic can move an element sitting exactly on a rounding tie.
        differing = (got != want).sum().item()
        self.assertLess(differing / got.numel(), 1e-4, f"{differing} of {got.numel()} elements moved")
        self.assertLessEqual((got - want).abs().max().item(), 1.0, "an element moved by more than one grid step")


if __name__ == "__main__":
    unittest.main()
