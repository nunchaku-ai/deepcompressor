# -*- coding: utf-8 -*-
"""The opt-in FP8 scale sweep: off is bit-exact, on is never worse and stays representable."""

import torch

from deepcompressor.data.dtype import QuantDataType
from deepcompressor.quantizer.config.base import QuantizerConfig
from deepcompressor.quantizer.impl.simple import simple_quantize
from deepcompressor.quantizer.processor import Quantizer


from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent / "data"
SCALE_DTYPE = QuantDataType.from_str("sfp8_e4m3_nan")


def _quantizer() -> Quantizer:
    return Quantizer(
        QuantizerConfig(
            dtype=QuantDataType.from_str("sfp4_e2m1_all"),
            zero_point=None,
            group_shapes=((-1, -1, -1), (1, 16, 1, 1, 1)),
            scale_dtypes=(None, SCALE_DTYPE),
        ),
        develop_dtype=torch.float32,
    )


def _weight() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(128, 256, dtype=torch.float32)


def test_off_by_default_is_todays_behaviour():
    """`scale_sweep=False` (and unset) must reproduce the pre-change result bit for bit."""
    weight = _weight()
    unset = _quantizer().quantize(weight, return_with_dequant=True).data
    explicit = _quantizer().quantize(weight, return_with_dequant=True, scale_sweep=False).data
    assert torch.equal(unset, explicit)
    baseline = torch.load(str(_DATA_DIR / "scale_sweep_baseline.pt"), weights_only=True)
    assert torch.equal(baseline["weight"], weight)
    assert torch.equal(baseline["dequantized"], unset)


def test_sweep_reduces_reconstruction_error():
    weight = _weight()
    nearest = _quantizer().quantize(weight, return_with_dequant=True).data
    swept = _quantizer().quantize(weight, return_with_dequant=True, scale_sweep=True).data
    nearest_error = (weight - nearest).square().sum()
    swept_error = (weight - swept).square().sum()
    assert swept_error < nearest_error, (float(swept_error), float(nearest_error))
    # and per 16-element block it is never worse -- the sweep is an argmin over a candidate set
    # that includes what nearest rounding picked
    blocks = weight.view(128, -1, 16)
    per_block_nearest = (blocks - nearest.view_as(blocks)).square().sum(dim=-1)
    per_block_swept = (blocks - swept.view_as(blocks)).square().sum(dim=-1)
    assert (per_block_swept <= per_block_nearest + 1e-6 * per_block_nearest).all()


def test_swept_scale_stays_representable():
    weight = _weight()
    result = _quantizer().quantize(weight, return_with_dequant=True, return_with_quant=True, scale_sweep=True)
    step_scale = result.scale.get_child(0)
    leaf = step_scale._leaves[-1]
    rounded = simple_quantize(leaf.clone(), has_zero_point=False, quant_dtype=SCALE_DTYPE)
    assert torch.equal(leaf, rounded)
    # the sweep must actually have moved some blocks off the nearest-rounded scale
    nearest = _quantizer().quantize(weight, return_with_dequant=True, return_with_quant=True)
    nearest_leaf = nearest.scale.get_child(0)._leaves[-1]
    assert not torch.equal(leaf, nearest_leaf)
    # and the composed scale must equal the product of its leaves (the rebuild is consistent)
    assert torch.allclose(step_scale.data, step_scale._leaves[0].expand_as(leaf) * leaf)


def test_zero_blocks_are_harmless():
    weight = _weight()
    weight[0, :32] = 0.0  # two all-zero blocks
    swept = _quantizer().quantize(weight, return_with_dequant=True, scale_sweep=True).data
    assert torch.equal(swept[0, :32], torch.zeros(32))
    assert not swept.isnan().any() and not swept.isinf().any()


def _input_cache(weight: torch.Tensor, skew: bool) -> "TensorCache":
    from deepcompressor.data.cache import TensorCache

    torch.manual_seed(1)
    inputs = torch.randn(512, weight.shape[1], dtype=torch.float32)
    if skew:
        inputs[:, : weight.shape[1] // 2] *= 30.0  # first half of the channels dominate
    return TensorCache(data=[inputs], channels_dim=-1, num_cached=512, num_total=512, num_samples=512)


def test_imatrix_off_keeps_the_unweighted_sweep():
    """`scale_sweep_imatrix=False` must reproduce the pre-imatrix swept result bit for bit."""
    weight = _weight()
    swept = _quantizer().quantize(weight, return_with_dequant=True, scale_sweep=True).data
    baseline = torch.load(
        str(_DATA_DIR / "scale_sweep_unweighted_baseline.pt"), weights_only=True
    )
    assert torch.equal(baseline["weight"], weight)
    assert torch.equal(baseline["dequantized"], swept)


def test_imatrix_minimises_the_weighted_error():
    """Under the weighted metric, the weighted argmin cannot lose to the unweighted argmin."""
    weight = _weight()
    cache = _input_cache(weight, skew=True)
    moments = cache.data[0].square().mean(dim=0)
    plain = _quantizer().quantize(weight, return_with_dequant=True, scale_sweep=True).data
    weighted = _quantizer().quantize(
        weight, return_with_dequant=True, scale_sweep=True, scale_sweep_imatrix=True, inputs=cache
    ).data
    assert not torch.equal(plain, weighted)  # the skewed channels must actually change choices

    def weighted_error(dequantized):
        return float(((weight - dequantized).square() * moments).sum())

    assert weighted_error(weighted) <= weighted_error(plain)
    # and the unweighted argmin keeps winning the unweighted metric
    assert float((weight - plain).square().sum()) <= float((weight - weighted).square().sum())


def test_imatrix_without_inputs_falls_back_to_unweighted():
    weight = _weight()
    plain = _quantizer().quantize(weight, return_with_dequant=True, scale_sweep=True).data
    fallback = _quantizer().quantize(
        weight, return_with_dequant=True, scale_sweep=True, scale_sweep_imatrix=True
    ).data
    assert torch.equal(plain, fallback)
