import torch
import torch.nn as nn

from deepcompressor.nn.patch.linear import FusedQKVLinear


def _linears(in_features: int = 12, out_features=(12, 4, 4), bias: bool = True):
    return [nn.Linear(in_features, out_features_i, bias=bias) for out_features_i in out_features]


def test_fused_qkv_linear_matches_unequal_gqa_projections():
    torch.manual_seed(0)
    projections = _linears()
    inputs = torch.randn(2, 7, 12)
    expected = tuple(projection(inputs) for projection in projections)

    fused = FusedQKVLinear.from_linears(projections)
    actual = fused.split_outputs(fused(inputs))

    assert fused.out_features_list == (12, 4, 4)
    for actual_part, expected_part in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_part, expected_part, rtol=1e-6, atol=1e-7)
