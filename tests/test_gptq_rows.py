# -*- coding: utf-8 -*-
"""GPTQ's output rows are independent, and this is what says so.

GPTQ eliminates columns in order, and the error of column ``k`` is propagated into every column
after it -- which is why the input dimension cannot be divided. The output dimension is a different
matter. The Cholesky factor is built from the inputs alone and is shared read-only across rows; the
per-column update is an outer product of a per-row error against one shared row of that factor. No
row ever reads another row.

That makes the row axis the one place a single dominant projection can be divided across ranks,
which is worth having: a block whose feed-forward is half its weight bounds the whole block at
about twice the serial time however many ranks are given to it, and splitting that one matrix by
rows removes the bound.

This asserts the premise before anything is built on it: quantizing the whole matrix and
quantizing row slices separately must agree exactly, not approximately. Approximately would mean
the rows do interact and the idea is wrong.
"""

import unittest

import torch

from deepcompressor.data.cache import TensorCache
from deepcompressor.data.dtype import QuantDataType
from deepcompressor.data.zero import ZeroPointDomain
from deepcompressor.quantizer.kernel.gptq import gptq_quantize
from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig

IN_FEATURES, OUT_FEATURES, GROUP, SAMPLES = 64, 32, 16, 8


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


def _case(seed: int = 20260810):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator)
    # One scale per (output row, input group), which is what the loop indexes into.
    view_shape = torch.Size((OUT_FEATURES, 1, IN_FEATURES // GROUP, GROUP))
    scale = weight.view(view_shape).abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-5) / 7
    zero = torch.zeros_like(scale)
    inputs = TensorCache(
        data=[torch.randn(SAMPLES, IN_FEATURES, generator=generator)],
        channels_dim=-1,
        num_cached=SAMPLES,
        num_total=SAMPLES,
        num_samples=SAMPLES,
    )
    return weight, view_shape, scale, zero, inputs


def _quantize(weight, view_shape, scale, zero, inputs, rows=None, by_argument=False):
    """Quantize the whole matrix, or a slice of its output rows.

    Two ways of asking for a slice: cut the tensors up beforehand, or hand the whole thing over
    with the slice named. They have to agree -- the first is what the premise is about, the second
    is what the ranks will actually call.
    """
    if rows is not None and not by_argument:
        weight = weight[rows].contiguous()
        scale = scale[rows].contiguous()
        zero = zero[rows].contiguous()
        view_shape = torch.Size((weight.shape[0],) + tuple(view_shape[1:]))
    return gptq_quantize(
        weight,
        view_shape=view_shape,
        quant_dtype=QuantDataType.from_str("sint4"),
        zero_domain=None,
        scale=scale,
        zero=zero,
        gptq_config=_config(),
        inputs=inputs,
        row_groups=rows if by_argument else None,
    )


class RowIndependenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = _case()
        self.whole = _quantize(*self.case)

    def test_two_halves_agree_with_the_whole(self) -> None:
        half = OUT_FEATURES // 2
        top = _quantize(*self.case, rows=slice(0, half))
        bottom = _quantize(*self.case, rows=slice(half, OUT_FEATURES))
        joined = torch.cat([top, bottom], dim=0)
        self.assertEqual(joined.shape, self.whole.shape)
        self.assertTrue(
            torch.equal(joined, self.whole),
            "quantizing rows separately changed the answer, so the rows are not independent",
        )

    def test_four_slices_agree_with_the_whole(self) -> None:
        """Four ranks is the case this exists for."""
        step = OUT_FEATURES // 4
        parts = [_quantize(*self.case, rows=slice(i * step, (i + 1) * step)) for i in range(4)]
        self.assertTrue(torch.equal(torch.cat(parts, dim=0), self.whole))

    def test_an_uneven_split_also_agrees(self) -> None:
        """A world size that does not divide the rows is the normal case, not an edge one."""
        bounds = [0, 7, 18, 25, OUT_FEATURES]
        parts = [_quantize(*self.case, rows=slice(a, b)) for a, b in zip(bounds, bounds[1:], strict=False)]
        self.assertTrue(torch.equal(torch.cat(parts, dim=0), self.whole))

    def test_a_single_row_agrees(self) -> None:
        """The finest split there is; if anything couples rows, this is where it shows."""
        parts = [_quantize(*self.case, rows=slice(i, i + 1)) for i in range(OUT_FEATURES)]
        self.assertTrue(torch.equal(torch.cat(parts, dim=0), self.whole))

    def test_the_row_groups_argument_agrees_with_slicing_beforehand(self) -> None:
        """What the ranks will call, against what the premise was established on."""
        half = OUT_FEATURES // 2
        for rows in (slice(0, half), slice(half, OUT_FEATURES), slice(7, 25)):
            cut = _quantize(*self.case, rows=rows)
            named = _quantize(*self.case, rows=rows, by_argument=True)
            self.assertTrue(torch.equal(cut, named), f"rows={rows}")

    def test_four_named_slices_rebuild_the_whole(self) -> None:
        """The end-to-end claim: four ranks, one weight, the same answer as one rank."""
        step = OUT_FEATURES // 4
        parts = [
            _quantize(*self.case, rows=slice(i * step, (i + 1) * step), by_argument=True) for i in range(4)
        ]
        self.assertTrue(torch.equal(torch.cat(parts, dim=0), self.whole))

    def test_naming_every_row_changes_nothing(self) -> None:
        self.assertTrue(
            torch.equal(_quantize(*self.case, rows=slice(0, OUT_FEATURES), by_argument=True), self.whole)
        )

    def test_the_quantization_actually_did_something(self) -> None:
        """Otherwise every assertion above holds for the trivial reason."""
        weight = self.case[0]
        self.assertFalse(torch.equal(self.whole.view(weight.shape), weight))


if __name__ == "__main__":
    unittest.main()
