# -*- coding: utf-8 -*-
"""QwenImage Nunchaku export policy."""

from .base import BlockVariantSpec, LayerSpec, ModelExportSpec

QWENIMAGE_EXPORT_SPEC = ModelExportSpec(
    name="qwenimage",
    model_name_patterns=("*qwenimage*", "*qwen2vl*"),
    block_variants=(
        BlockVariantSpec(
            name="double",
            path_pattern="transformer_blocks.*",
            layers=(
                LayerSpec(
                    "img_mod.1", ("img_mod.1",), converter="adanorm_mod", smooth_name="img_mod.1"
                ),
                LayerSpec(
                    "txt_mod.1", ("txt_mod.1",), converter="adanorm_mod", smooth_name="txt_mod.1"
                ),
                LayerSpec(
                    "attn.to_qkv",
                    ("attn.to_q", "attn.to_k", "attn.to_v"),
                    smooth_name="attn.to_q",
                    branch_name="attn.to_q",
                ),
                LayerSpec(
                    "attn.add_qkv_proj",
                    ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
                    smooth_name="attn.add_k_proj",
                    branch_name="attn.add_k_proj",
                ),
                LayerSpec("attn.norm_q", ("attn.norm_q",), converter="copy"),
                LayerSpec("attn.norm_k", ("attn.norm_k",), converter="copy"),
                LayerSpec("attn.norm_added_q", ("attn.norm_added_q",), converter="copy"),
                LayerSpec("attn.norm_added_k", ("attn.norm_added_k",), converter="copy"),
                LayerSpec(
                    "attn.to_out.0",
                    ("attn.to_out.0",),
                    smooth_name="attn.to_out.0",
                    branch_name="attn.to_out.0",
                ),
                LayerSpec(
                    "attn.to_add_out",
                    ("attn.to_add_out",),
                    smooth_name="attn.to_add_out",
                    branch_name="attn.to_add_out",
                ),
                LayerSpec(
                    "img_mlp.net.0.proj",
                    ("img_mlp.net.0.proj",),
                    smooth_name="img_mlp.net.0.proj",
                    branch_name="img_mlp.net.0.proj",
                ),
                LayerSpec(
                    "img_mlp.net.2",
                    ("img_mlp.net.2",),
                    smooth_name="img_mlp.net.2",
                    branch_name="img_mlp.net.2",
                ),
                LayerSpec(
                    "txt_mlp.net.0.proj",
                    ("txt_mlp.net.0.proj",),
                    smooth_name="txt_mlp.net.0.proj",
                    branch_name="txt_mlp.net.0.proj",
                ),
                LayerSpec(
                    "txt_mlp.net.2",
                    ("txt_mlp.net.2",),
                    smooth_name="txt_mlp.net.2",
                    branch_name="txt_mlp.net.2",
                ),
            ),
        ),
    ),
)
