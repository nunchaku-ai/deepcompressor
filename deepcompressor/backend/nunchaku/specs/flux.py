# -*- coding: utf-8 -*-
"""Flux family Nunchaku export policies."""

from .base import BlockVariantSpec, LayerSpec, LinearOutputPolicy, ModelExportSpec, OutputPolicy

_FLUX_DOUBLE = BlockVariantSpec(
    name="double",
    path_pattern="transformer_blocks.*",
    layers=(
        LayerSpec("norm1.linear", ("norm1.linear",), converter="adanorm_zero"),
        LayerSpec("norm1_context.linear", ("norm1_context.linear",), converter="adanorm_zero"),
        LayerSpec(
            "qkv_proj",
            ("attn.to_q", "attn.to_k", "attn.to_v"),
            smooth_name="attn.to_q",
            branch_name="attn.to_q",
        ),
        LayerSpec(
            "qkv_proj_context",
            ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
            smooth_name="attn.add_k_proj",
            branch_name="attn.add_k_proj",
        ),
        LayerSpec("norm_q", ("attn.norm_q",), converter="copy"),
        LayerSpec("norm_k", ("attn.norm_k",), converter="copy"),
        LayerSpec("norm_added_q", ("attn.norm_added_q",), converter="copy"),
        LayerSpec("norm_added_k", ("attn.norm_added_k",), converter="copy"),
        LayerSpec(
            "out_proj", ("attn.to_out.0",), smooth_name="attn.to_out.0", branch_name="attn.to_out.0"
        ),
        LayerSpec(
            "out_proj_context",
            ("attn.to_add_out",),
            smooth_name="attn.to_add_out",
            branch_name="attn.to_add_out",
        ),
        LayerSpec(
            "mlp_fc1", ("ff.net.0.proj",), smooth_name="ff.net.0.proj", branch_name="ff.net.0.proj"
        ),
        LayerSpec("mlp_fc2", ("ff.net.2",), smooth_name="ff.net.2", branch_name="ff.net.2"),
        LayerSpec(
            "mlp_context_fc1",
            ("ff_context.net.0.proj",),
            smooth_name="ff_context.net.0.proj",
            branch_name="ff_context.net.0.proj",
        ),
        LayerSpec(
            "mlp_context_fc2",
            ("ff_context.net.2",),
            smooth_name="ff_context.net.2",
            branch_name="ff_context.net.2",
        ),
    ),
)

_FLUX_SINGLE = BlockVariantSpec(
    name="single",
    path_pattern="single_transformer_blocks.*",
    layers=(
        LayerSpec("norm.linear", ("norm.linear",), converter="adanorm_single"),
        LayerSpec(
            "qkv_proj",
            ("attn.to_q", "attn.to_k", "attn.to_v"),
            smooth_name="attn.to_q",
            branch_name="attn.to_q",
        ),
        LayerSpec("norm_q", ("attn.norm_q",), converter="copy"),
        LayerSpec("norm_k", ("attn.norm_k",), converter="copy"),
        LayerSpec(
            "out_proj",
            ("proj_out.linears.0",),
            smooth_name="proj_out.linears.0",
            branch_name="proj_out.linears.0",
        ),
        LayerSpec("mlp_fc1", ("proj_mlp",), smooth_name="attn.to_q", branch_name="proj_mlp"),
        LayerSpec(
            "mlp_fc2",
            ("proj_out.linears.1",),
            smooth_name="proj_out.linears.1",
            branch_name="proj_out.linears.1",
        ),
    ),
)

_KLEIN_DOUBLE = BlockVariantSpec(
    name="klein_double",
    path_pattern="transformer_blocks.*",
    match_all=("ff.linear_in", "ff_context.linear_in"),
    layers=(
        LayerSpec("norm_q", ("attn.norm_q",), converter="copy"),
        LayerSpec("norm_k", ("attn.norm_k",), converter="copy"),
        LayerSpec("norm_added_q", ("attn.norm_added_q",), converter="copy"),
        LayerSpec("norm_added_k", ("attn.norm_added_k",), converter="copy"),
        LayerSpec(
            "qkv_proj",
            ("attn.to_q", "attn.to_k", "attn.to_v"),
            smooth_name="attn.to_q",
            branch_name="attn.to_q",
        ),
        LayerSpec(
            "qkv_proj_context",
            ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
            smooth_name="attn.add_k_proj",
            branch_name="attn.add_k_proj",
        ),
        LayerSpec(
            "out_proj", ("attn.to_out.0",), smooth_name="attn.to_out.0", branch_name="attn.to_out.0"
        ),
        LayerSpec(
            "out_proj_context",
            ("attn.to_add_out",),
            smooth_name="attn.to_add_out",
            branch_name="attn.to_add_out",
        ),
        LayerSpec("mlp_fc1", ("ff.linear_in",), smooth_name="ff.linear_in", branch_name="ff.linear_in"),
        LayerSpec("mlp_fc2", ("ff.linear_out",), smooth_name="ff.linear_out", branch_name="ff.linear_out"),
        LayerSpec(
            "mlp_context_fc1",
            ("ff_context.linear_in",),
            smooth_name="ff_context.linear_in",
            branch_name="ff_context.linear_in",
        ),
        LayerSpec(
            "mlp_context_fc2",
            ("ff_context.linear_out",),
            smooth_name="ff_context.linear_out",
            branch_name="ff_context.linear_out",
        ),
    ),
)

_KLEIN_SINGLE = BlockVariantSpec(
    name="klein_single",
    path_pattern="single_transformer_blocks.*",
    match_all=("attn.to_qkv_mlp_proj.linears.0", "attn.to_out.linears.1"),
    layers=(
        LayerSpec("norm_q", ("attn.norm_q",), converter="copy"),
        LayerSpec("norm_k", ("attn.norm_k",), converter="copy"),
        LayerSpec(
            "qkv_proj",
            (
                "attn.to_qkv_mlp_proj.linears.0",
                "attn.to_qkv_mlp_proj.linears.1",
                "attn.to_qkv_mlp_proj.linears.2",
            ),
            smooth_name="attn.to_qkv_mlp_proj.linears.0",
            branch_name="attn.to_qkv_mlp_proj.linears.0",
        ),
        LayerSpec(
            "out_proj",
            ("attn.to_out.linears.0",),
            smooth_name="attn.to_out.linears.0",
            branch_name="attn.to_out.linears.0",
        ),
        LayerSpec(
            "mlp_fc1",
            ("attn.to_qkv_mlp_proj.linears.3",),
            smooth_name="attn.to_qkv_mlp_proj.linears.0",
            branch_name="attn.to_qkv_mlp_proj.linears.3",
        ),
        LayerSpec(
            "mlp_fc2",
            ("attn.to_out.linears.1",),
            smooth_name="attn.to_out.linears.1",
            branch_name="attn.to_out.linears.1",
        ),
    ),
)

FLUX1_EXPORT_SPEC = ModelExportSpec(
    name="flux.1",
    block_variants=(_FLUX_DOUBLE, _FLUX_SINGLE),
    output_policy=OutputPolicy.for_linear(LinearOutputPolicy.Flux1Legacy),
    model_name_patterns=("*flux*", "*kontext*"),
)

FLUX2_EXPORT_SPEC = ModelExportSpec(
    name="flux2",
    block_variants=(_KLEIN_DOUBLE, _KLEIN_SINGLE, _FLUX_DOUBLE, _FLUX_SINGLE),
    output_policy=OutputPolicy.for_linear(LinearOutputPolicy.Flux2RenameCompat),
    model_name_patterns=("*klein*", "*flux2*"),
)
