# -*- coding: utf-8 -*-
"""Flux family Nunchaku export policies."""

from .base import BlockVariantSpec, LayerSpec, LinearOutputPolicy, ModelExportSpec, OutputPolicy

_FLUX_DOUBLE = BlockVariantSpec(
    name="double",
    path_pattern="transformer_blocks.*",
    layers=(
        LayerSpec("norm1.linear", ("norm1.linear",), converter="adanorm_zero"),
        LayerSpec("qkv_proj", ("attn.to_q", "attn.to_k", "attn.to_v"), smooth_name="attn.to_q"),
        LayerSpec(
            "qkv_proj_context",
            ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
            smooth_name="attn.add_k_proj",
        ),
        LayerSpec("out_proj", ("attn.to_out.0",), smooth_name="attn.to_out.0"),
        LayerSpec("out_proj_context", ("attn.to_add_out",), smooth_name="attn.to_out.0"),
        LayerSpec("mlp_fc1", ("ff.net.0.proj",), smooth_name="ff.net.0.proj"),
        LayerSpec("mlp_fc2", ("ff.net.2",), smooth_name="ff.net.2"),
        LayerSpec("mlp_context_fc1", ("ff_context.net.0.proj",), smooth_name="ff_context.net.0.proj"),
        LayerSpec("mlp_context_fc2", ("ff_context.net.2",), smooth_name="ff_context.net.2"),
    ),
)

_FLUX_SINGLE = BlockVariantSpec(
    name="single",
    path_pattern="single_transformer_blocks.*",
    layers=(
        LayerSpec("norm.linear", ("norm.linear",), converter="adanorm_single"),
        LayerSpec("qkv_proj", ("attn.to_q", "attn.to_k", "attn.to_v"), smooth_name="attn.to_q"),
        LayerSpec("out_proj", ("proj_out.linears.0",), smooth_name="proj_out.linears.0"),
        LayerSpec("mlp_fc1", ("proj_mlp",), smooth_name="attn.to_q"),
        LayerSpec("mlp_fc2", ("proj_out.linears.1",), smooth_name="proj_out.linears.1"),
    ),
)

FLUX1_EXPORT_SPEC = ModelExportSpec(
    name="flux.1",
    block_variants=(_FLUX_DOUBLE, _FLUX_SINGLE),
    output_policy=OutputPolicy.for_linear(LinearOutputPolicy.Flux1Legacy),
)

FLUX2_EXPORT_SPEC = ModelExportSpec(
    name="flux2",
    block_variants=(_FLUX_DOUBLE, _FLUX_SINGLE),
    output_policy=OutputPolicy.for_linear(LinearOutputPolicy.Flux2RenameCompat),
)
