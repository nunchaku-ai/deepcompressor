# -*- coding: utf-8 -*-
"""GPTQ has to compensate each column against that column's own statistics.

The weight is regrouped before quantization -- ``(#g1, gs1, #g2, gs2, ...)`` becomes
``(#g1, #g2, ..., gs1, gs2, ...)`` -- while the Hessian is built from inputs that arrive in the
natural unfolded order. Unless one of the two is reordered, column ``j`` of the weight and column
``j`` of the Hessian are different input features as soon as more than one input dimension is
grouped.

A weight with a single column dimension is unaffected, which is every linear layer and therefore
every transformer. A convolution grouped along its input channels is affected, and the failure is
worse than a missing optimisation: GPTQ compensating against the wrong statistics came out about
two and a half times *worse* than plain round-to-nearest, with nothing raised and nothing logged.
"""

import unittest

import torch

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.data.cache import TensorCache
from deepcompressor.data.dtype import QuantDataType
from deepcompressor.quantizer.kernel.gptq import gptq_quantize
from deepcompressor.quantizer.kernel.rtn import rtn_quantize

OUT, IN, KH, KW, SAMPLES = 16, 24, 3, 3, 512


def _config():
    parser = DiffusionPtqRunConfig.get_parser()
    run, _ = parser.parse_args(
        [
            "examples/diffusion/configs/model/flux.1-dev.yaml",
            "examples/diffusion/configs/svdquant/int4.yaml",
            "examples/diffusion/configs/svdquant/gptq.yaml",
        ]
    )
    return run.quant.wgts.kernel_gptq


def _case(group_shape, seed=20260812):
    """A convolution weight, its grouped view, and correlated inputs to build a Hessian from."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(OUT, IN, KH, KW, generator=generator)
    columns = IN * KH * KW
    # The scale is per (row group, column group); the view interleaves counts and sizes.
    view_shape, sizes = [], (OUT, IN, KH, KW)
    for dim, size in enumerate(sizes):
        group = size if group_shape[dim] < 0 else group_shape[dim]
        view_shape += [size // group, group]
    view_shape = torch.Size(view_shape)
    scale = weight.view(view_shape).abs().amax(dim=(1, 3, 5, 7), keepdim=True).clamp_min(1e-5) / 7
    # Correlated inputs: a Hessian with structure is what GPTQ has to exploit.
    mixing = torch.randn(columns, columns, generator=generator) / columns**0.5
    inputs = TensorCache(
        data=[torch.randn(SAMPLES, columns, generator=generator) @ mixing],
        channels_dim=-1,
        num_cached=SAMPLES,
        num_total=SAMPLES,
        num_samples=SAMPLES,
    )
    return weight, view_shape, scale, torch.zeros_like(scale), inputs


def _dequantized(quantized, view_shape, scale, weight):
    return (quantized.view(view_shape) * scale).view(weight.shape)


def _proxy_loss(weight, dequantized, inputs):
    """``||X (W - Ŵ)ᵀ||²`` -- the quantity GPTQ exists to reduce, and RTN ignores."""
    error = (weight - dequantized).reshape(weight.shape[0], -1)
    return float((inputs.data[0] @ error.t()).square().sum())


def _quantize(kernel, weight, view_shape, scale, zero, inputs):
    common = {
        "view_shape": view_shape,
        "quant_dtype": QuantDataType.from_str("sint4"),
        "zero_domain": None,
        "scale": scale,
        "zero": zero,
    }
    if kernel == "gptq":
        return gptq_quantize(weight, gptq_config=_config(), inputs=inputs, **common)
    return rtn_quantize(weight, **common)


class ColumnOrderTest(unittest.TestCase):
    """GPTQ must beat round-to-nearest on the objective it optimises, for every grouping."""

    #: The last two group a second input dimension, which is what reorders the columns.
    SHAPES = {
        "no grouping": (1, -1, -1, -1),
        "input channels only": (1, 8, -1, -1),
        "input channels and height": (1, 8, 1, -1),
        "every input dimension": (1, 8, 1, 1),
    }

    def _losses(self, group_shape):
        weight, view_shape, scale, zero, inputs = _case(group_shape)
        losses = {}
        for kernel in ("rtn", "gptq"):
            quantized = _quantize(kernel, weight.clone(), view_shape, scale, zero, inputs)
            losses[kernel] = _proxy_loss(weight, _dequantized(quantized, view_shape, scale, weight), inputs)
        return losses

    def test_gptq_beats_round_to_nearest_whatever_is_grouped(self) -> None:
        for label, group_shape in self.SHAPES.items():
            with self.subTest(label):
                losses = self._losses(group_shape)
                self.assertLess(
                    losses["gptq"],
                    losses["rtn"],
                    f"GPTQ is worse than doing nothing on {label}: "
                    f"{losses['gptq']:.4g} vs {losses['rtn']:.4g}",
                )

    def test_a_linear_weight_is_untouched_by_the_reordering(self) -> None:
        """The permutation is the identity for a single column dimension, and must cost nothing."""
        from deepcompressor.quantizer.kernel.gptq import _column_regrouping

        self.assertIsNone(_column_regrouping(torch.Size((4, 8, 2, 16)), torch.device("cpu")))

    def test_the_reordering_matches_the_weight_and_is_a_permutation(self) -> None:
        """What it claims to be: where each regrouped column sat in the natural order."""
        from deepcompressor.quantizer.kernel.gptq import _column_regrouping

        view_shape = torch.Size((1, OUT, IN // 8, 8, KH, 1, KW, 1))
        regroup = _column_regrouping(view_shape, torch.device("cpu"))
        self.assertEqual(sorted(regroup.tolist()), list(range(IN * KH * KW)), "not a permutation")
        # The same rearrangement the weight gets, applied to an index instead of a value.
        natural = torch.arange(IN * KH * KW).view(IN // 8, 8, KH, 1, KW, 1)
        expected = natural.permute(0, 2, 4, 1, 3, 5).reshape(-1)
        self.assertTrue(torch.equal(regroup, expected))


if __name__ == "__main__":
    unittest.main()
