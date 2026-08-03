# -*- coding: utf-8 -*-
"""QwenImage Nunchaku export policy."""

from .base import BlockVariantSpec, LayerSpec, ModelExportSpec

QWENIMAGE_EXPORT_SPEC = ModelExportSpec(
    name="qwenimage",
    block_variants=(
        BlockVariantSpec(
            name="double",
            path_pattern="transformer_blocks.*",
            layers=(
                LayerSpec("img_mod.1", ("img_mod.1",), converter="adanorm_mod"),
                LayerSpec("txt_mod.1", ("txt_mod.1",), converter="adanorm_mod"),
                LayerSpec("attn.to_qkv", ("attn.to_q", "attn.to_k", "attn.to_v"), smooth_name="attn.to_q"),
                LayerSpec(
                    "attn.add_qkv_proj",
                    ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
                    smooth_name="attn.add_k_proj",
                ),
                LayerSpec("attn.to_out.0", ("attn.to_out.0",), smooth_name="attn.to_out.0"),
                LayerSpec("attn.to_add_out", ("attn.to_add_out",), smooth_name="attn.to_out.0"),
                LayerSpec("img_mlp.net.0.proj", ("img_mlp.net.0.proj",), smooth_name="img_mlp.net.0.proj"),
                LayerSpec("img_mlp.net.2", ("img_mlp.net.2",), smooth_name="img_mlp.net.2"),
                LayerSpec("txt_mlp.net.0.proj", ("txt_mlp.net.0.proj",), smooth_name="txt_mlp.net.0.proj"),
                LayerSpec("txt_mlp.net.2", ("txt_mlp.net.2",), smooth_name="txt_mlp.net.2"),
            ),
        ),
    ),
)
