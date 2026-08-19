# -*- coding: utf-8 -*-
"""Rounding through a codebook must not launch a CUDA kernel on host memory."""

import unittest

import torch

from deepcompressor.data.dtype import QuantDataType
from deepcompressor.quantizer.impl.simple import simple_quantize

CUDA = torch.cuda.is_available()
FLOAT_POINT = "sfp4_e2m1_all"


class CodebookOnHostTest(unittest.TestCase):
    def test_rounding_a_host_tensor_leaves_the_device_usable(self) -> None:
        """The failure this guards against does not surface where it is caused.

        Handing host pointers to the extension's CUDA kernel corrupts the context, and the
        next unrelated CUDA call is what raises. A model built on the host -- which is how
        Klein is built, and where every block sits while the blocks are streamed -- reaches
        this path with host tensors.
        """
        codebook = QuantDataType.from_str(FLOAT_POINT).get_codebook(device="cpu")
        codebook.round(torch.randn(64, 32))
        if not CUDA:
            self.skipTest("nothing to corrupt")
        probe = torch.randn(8, 8, device="cuda")
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(probe).all(), "the device was left unusable")

    def test_a_host_tensor_rounds_to_the_book(self) -> None:
        book = QuantDataType.from_str(FLOAT_POINT).get_codebook(device="cpu")
        values = set(book.values[: book.size].tolist())
        rounded = book.round(torch.randn(128, 16) * 3)
        self.assertTrue(set(rounded.reshape(-1).tolist()).issubset(values))

    def test_the_nearest_value_is_the_one_chosen(self) -> None:
        book = QuantDataType.from_str(FLOAT_POINT).get_codebook(device="cpu")
        values = book.values[: book.size]
        tensor = torch.randn(256, 8) * 4
        rounded = book.round(tensor)
        nearest = values[(tensor.reshape(-1, 1) - values.reshape(1, -1)).abs().argmin(dim=1)]
        self.assertTrue(torch.equal(rounded.reshape(-1), nearest))

    @unittest.skipUnless(CUDA, "needs a device to compare against")
    def test_the_host_answer_is_the_device_answer(self) -> None:
        dtype = QuantDataType.from_str(FLOAT_POINT)
        tensor = torch.randn(128, 64) * 2
        host = simple_quantize(tensor.clone(), quant_dtype=dtype, has_zero_point=False)
        device = simple_quantize(tensor.clone().cuda(), quant_dtype=dtype, has_zero_point=False)
        self.assertTrue(torch.equal(host, device.cpu()))


if __name__ == "__main__":
    unittest.main()
