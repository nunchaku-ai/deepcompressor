# -*- coding: utf-8 -*-
"""Wan Nunchaku export policy."""

from .base import BlockVariantSpec, LayerSpec, ModelExportSpec

WAN2_EXPORT_SPEC = ModelExportSpec(
    name="wan2",
    model_name_patterns=("*wan*",),
    block_variants=(
        BlockVariantSpec(
            name="double",
            path_pattern="blocks.*",
            passthrough=("scale_shift_table", "norm2.weight", "norm2.bias"),
            layers=(
                LayerSpec(
                    "attn1.to_qkv",
                    ("attn1.to_q", "attn1.to_k", "attn1.to_v"),
                    smooth_name="attn1.to_q",
                    branch_name="attn1.to_q",
                ),
                LayerSpec("attn1.norm_q", ("attn1.norm_q",), converter="copy"),
                LayerSpec("attn1.norm_k", ("attn1.norm_k",), converter="copy"),
                LayerSpec(
                    "attn1.to_out.0",
                    ("attn1.to_out.0",),
                    smooth_name="attn1.to_out.0",
                    branch_name="attn1.to_out.0",
                ),
                LayerSpec(
                    "attn2.to_q",
                    ("attn2.to_q",),
                    smooth_name="attn2.to_q",
                    branch_name="attn2.to_q",
                ),
                LayerSpec(
                    "attn2.to_kv",
                    ("attn2.to_k", "attn2.to_v"),
                    smooth_name="attn2.to_k",
                    branch_name="attn2.to_k",
                ),
                LayerSpec("attn2.norm_q", ("attn2.norm_q",), converter="copy"),
                LayerSpec("attn2.norm_k", ("attn2.norm_k",), converter="copy"),
                LayerSpec(
                    "attn2.to_out.0",
                    ("attn2.to_out.0",),
                    smooth_name="attn2.to_out.0",
                    branch_name="attn2.to_out.0",
                ),
                LayerSpec(
                    "ffn.net.0.proj",
                    ("ffn.net.0.proj",),
                    smooth_name="ffn.net.0.proj",
                    branch_name="ffn.net.0.proj",
                ),
                LayerSpec(
                    "ffn.net.2.linear",
                    ("ffn.net.2",),
                    smooth_name="ffn.net.2",
                    branch_name="ffn.net.2",
                ),
            ),
        ),
    ),
)
