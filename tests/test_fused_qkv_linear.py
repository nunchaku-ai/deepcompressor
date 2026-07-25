import sys
from pathlib import Path

BOOGU_ROOT = Path(__file__).resolve().parents[1] / "Boogu-Image"
if BOOGU_ROOT.is_dir():
    sys.path.insert(0, BOOGU_ROOT.as_posix())

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from deepcompressor.app.diffusion.nn.patch import (  # noqa: E402
    remove_boogu_unfused_qkv,
    replace_boogu_attention_with_fused_qkv,
)
from deepcompressor.nn.patch.linear import FusedQKVLinear  # noqa: E402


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


class BooguImageTestProcessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_to_q, self.img_to_k, self.img_to_v = _linears()
        self.instruct_to_q, self.instruct_to_k, self.instruct_to_v = _linears()


class _Attention(nn.Module):
    def __init__(self, processor: nn.Module):
        super().__init__()
        self.processor = processor
        self.to_q, self.to_k, self.to_v = _linears()


def test_replace_boogu_attention_fuses_each_shared_input_group_once():
    torch.manual_seed(1)
    attention = _Attention(BooguImageTestProcessor())
    inputs = torch.randn(2, 5, 12)
    expected_self = tuple(projection(inputs) for projection in (attention.to_q, attention.to_k, attention.to_v))
    expected_img = tuple(
        projection(inputs)
        for projection in (attention.processor.img_to_q, attention.processor.img_to_k, attention.processor.img_to_v)
    )
    expected_instruct = tuple(
        projection(inputs)
        for projection in (
            attention.processor.instruct_to_q,
            attention.processor.instruct_to_k,
            attention.processor.instruct_to_v,
        )
    )

    replace_boogu_attention_with_fused_qkv(attention)

    assert isinstance(attention.to_qkv, FusedQKVLinear)
    assert isinstance(attention.processor.img_to_qkv, FusedQKVLinear)
    assert isinstance(attention.processor.instruct_to_qkv, FusedQKVLinear)
    for fused, expected in (
        (attention.to_qkv, expected_self),
        (attention.processor.img_to_qkv, expected_img),
        (attention.processor.instruct_to_qkv, expected_instruct),
    ):
        actual = fused.split_outputs(fused(inputs))
        for actual_part, expected_part in zip(actual, expected, strict=True):
            torch.testing.assert_close(actual_part, expected_part, rtol=1e-6, atol=1e-7)

    # Replacement is idempotent; checkpoint loading paths may call it more than once.
    fused_ids = (id(attention.to_qkv), id(attention.processor.img_to_qkv), id(attention.processor.instruct_to_qkv))
    replace_boogu_attention_with_fused_qkv(attention)
    assert fused_ids == (
        id(attention.to_qkv),
        id(attention.processor.img_to_qkv),
        id(attention.processor.instruct_to_qkv),
    )

    remove_boogu_unfused_qkv(attention)
    parameter_names = dict(attention.named_parameters())
    assert set(parameter_names) == {
        "to_qkv.weight",
        "to_qkv.bias",
        "processor.img_to_qkv.weight",
        "processor.img_to_qkv.bias",
        "processor.instruct_to_qkv.weight",
        "processor.instruct_to_qkv.bias",
    }


def test_boogu_double_block_uses_one_modulation_quantization_key():
    from boogu.models.transformers.transformer_boogu import BooguImageDoubleStreamTransformerBlock
    from deepcompressor.app.diffusion.nn.patch import (
        replace_boogu_feed_forward_with_fused_linear,
        shift_boogu_silu_linear_inputs,
    )
    from deepcompressor.app.diffusion.nn.struct import BooguTransformerBlockStruct

    block = BooguImageDoubleStreamTransformerBlock(
        dim=32,
        num_attention_heads=4,
        num_kv_heads=2,
        multiple_of=8,
        ffn_dim_multiplier=1.0,
        norm_eps=1e-5,
    )
    replace_boogu_attention_with_fused_qkv(block)
    replace_boogu_feed_forward_with_fused_linear(block)
    shift_boogu_silu_linear_inputs(block)
    struct = BooguTransformerBlockStruct.construct(block)

    joint_attn, self_attn = struct.attn_structs
    assert joint_attn.q_proj_name == joint_attn.qkv_proj_names[0]
    assert joint_attn.add_q_proj_name == joint_attn.add_qkv_proj_names[0]
    assert self_attn.q_proj_name == self_attn.qkv_proj_names[0]

    modulation = [
        (key, name)
        for key, name, _, _, field_name in struct.named_key_modules()
        if field_name.startswith("modulation")
    ]
    assert len(modulation) == 5
    assert {key for key, _ in modulation} == {"transformer_mod"}
    assert len({name for _, name in modulation}) == 5
