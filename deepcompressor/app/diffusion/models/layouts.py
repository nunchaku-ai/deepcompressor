# -*- coding: utf-8 -*-
"""Layout descriptors for the vanilla diffusers module vocabulary.

These are the shapes that more than one plugin relies on. Anything specific to a single
model belongs in that model's plugin instead.
"""

import typing as tp

import torch.nn as nn
from diffusers.models.activations import GEGLU, GELU, ApproximateGELU, SwiGLU
from diffusers.models.attention import FeedForward


from deepcompressor.nn.patch.linear import (
    ConcatLinear,
    FusedSwiGLUFeedForward,
    ShiftedLinear,
    SplitOutputLinear,
)

from .base import (
    ActivationCacheLayout,
    AttentionStructLayout,
    BlockReplayLayout,
    CachedActivation,
    CachedArgument,
    DenoiserCallLayout,
    FeedForwardStructLayout,
)

__all__ = [
    "default_activation_cache_layout",
    "default_attention_layout",
    "default_block_replay_layout",
    "default_denoiser_call_layout",
    "default_feed_forward_layout",
    "resolve_output_projection",
]

DIT_DENOISER_CALL_LAYOUT = DenoiserCallLayout(leading_argument="hidden_states")
"""Every transformer denoiser is called with the latents it denoises."""

UNET_DENOISER_CALL_LAYOUT = DenoiserCallLayout(
    leading_argument="sample",
    # A UNet may be called with a bare number for the timestep, which no batch can be split on.
    per_batch_arguments=("timestep",),
)


def default_denoiser_call_layout(module: nn.Module) -> DenoiserCallLayout:
    """Describe how a call of a stock diffusers denoiser is recorded."""
    from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel

    if isinstance(module, UNet2DConditionModel):
        return UNET_DENOISER_CALL_LAYOUT
    return DIT_DENOISER_CALL_LAYOUT

DEFAULT_BLOCK_REPLAY_LAYOUT = BlockReplayLayout(
    args=(
        ("hidden_states", CachedArgument.STREAMED),
        ("encoder_hidden_states", CachedArgument.STREAMED),
    ),
    outputs=("encoder_hidden_states", "hidden_states"),
    activation_kwargs=("hidden_states", "encoder_hidden_states", "temb"),
)
"""A dual-stream block reads and returns the two streams, each from the block before it."""


def default_block_replay_layout(module: nn.Module) -> BlockReplayLayout:
    """Describe how a stock diffusers transformer block is replayed."""
    return DEFAULT_BLOCK_REPLAY_LAYOUT


def default_activation_cache_layout(module: nn.Module) -> ActivationCacheLayout | None:
    """Describe the activations of a stock diffusers attention module.

    Attention is reached with sequences by some models and with images by others, so which
    dimension holds the channels is left to the first tensor that arrives.
    """
    from diffusers.models.attention_processor import Attention

    if not isinstance(module, Attention):
        return None
    return ActivationCacheLayout(
        inputs={"hidden_states": CachedActivation(), "encoder_hidden_states": CachedActivation()},
        outputs=CachedActivation(),
    )


def resolve_output_projection(module: nn.Module) -> tuple[nn.Linear, str] | None:
    """Resolve the ``to_out`` projection of an attention module, if it owns one."""
    to_out = getattr(module, "to_out", None)
    if to_out is None:
        return None
    if isinstance(to_out, nn.ModuleList):
        o_proj, o_proj_rname = to_out[0], "to_out.0"
    elif isinstance(to_out, ConcatLinear):
        o_proj, o_proj_rname = to_out.linears[0], "to_out.linears.0"
    elif isinstance(to_out, nn.Linear):
        o_proj, o_proj_rname = to_out, "to_out"
    else:
        raise RuntimeError(f"Unsupported to_out type: {type(to_out)}")
    assert isinstance(o_proj, nn.Linear)
    return o_proj, o_proj_rname


def default_attention_layout(module: nn.Module, *, parent: tp.Any = None) -> AttentionStructLayout | None:
    """Describe a stock diffusers attention module.

    Cross-attention modules expose their key/value projections through the ``add_*`` slots
    because those consume the encoder stream rather than the main hidden states.
    """
    # Newer diffusers attention classes no longer derive from ``Attention``, so match on the
    # projection naming convention they all share instead.
    if not hasattr(module, "to_q"):
        return None
    if getattr(module, "is_cross_attention", False):
        projections = dict(
            q_proj=module.to_q,
            q_proj_rname="to_q",
            add_k_proj=module.to_k,
            add_k_proj_rname="to_k",
            add_v_proj=module.to_v,
            add_v_proj_rname="to_v",
        )
    else:
        add_q_proj = getattr(module, "add_q_proj", None)
        add_k_proj = getattr(module, "add_k_proj", None)
        add_v_proj = getattr(module, "add_v_proj", None)
        add_o_proj = getattr(module, "to_add_out", None)
        projections = dict(
            q_proj=module.to_q,
            q_proj_rname="to_q",
            k_proj=module.to_k,
            k_proj_rname="to_k",
            v_proj=module.to_v,
            v_proj_rname="to_v",
            add_q_proj=add_q_proj,
            add_q_proj_rname="add_q_proj" if add_q_proj is not None else "",
            add_k_proj=add_k_proj,
            add_k_proj_rname="add_k_proj" if add_k_proj is not None else "",
            add_v_proj=add_v_proj,
            add_v_proj_rname="add_v_proj" if add_v_proj is not None else "",
            add_o_proj=add_o_proj,
            add_o_proj_rname="to_add_out" if add_o_proj is not None else "",
        )
    output = resolve_output_projection(module)
    fused_qkv_proj = getattr(module, "to_qkv", None)
    fused_add_qkv_proj = getattr(module, "to_added_qkv", None)
    return AttentionStructLayout(
        o_proj=output[0] if output is not None else None,
        o_proj_rname=output[1] if output is not None else "",
        fused_qkv_proj=fused_qkv_proj,
        fused_qkv_proj_rname="to_qkv" if fused_qkv_proj is not None else "",
        fused_add_qkv_proj=fused_add_qkv_proj,
        fused_add_qkv_proj_rname="to_added_qkv" if fused_add_qkv_proj is not None else "",
        with_rope=_default_with_rope(module),
        **projections,
    )


def _default_with_rope(module: nn.Module) -> bool:
    from ..nn.attention import DiffusionAttentionProcessor

    processor = getattr(module, "processor", None)
    if isinstance(processor, DiffusionAttentionProcessor):
        return processor.rope is not None
    return False


def default_feed_forward_layout(module: nn.Module) -> FeedForwardStructLayout | None:
    """Describe a stock diffusers feed-forward block."""
    if isinstance(module, FeedForward):
        layer_1, layer_2 = module.net[0], module.net[2]
        assert isinstance(layer_1, (GEGLU, GELU, ApproximateGELU, SwiGLU))
        up_proj, up_proj_rname = layer_1.proj, "net.0.proj"
        assert isinstance(up_proj, nn.Linear)
        down_proj, down_proj_rname = layer_2, "net.2"
        if isinstance(layer_1, GEGLU):
            act_type = "gelu_glu"
        elif isinstance(layer_1, SwiGLU):
            act_type = "swish_glu"
        else:
            assert layer_1.__class__.__name__.lower().endswith("gelu")
            act_type = "gelu"
            if isinstance(layer_2, ShiftedLinear):
                down_proj, down_proj_rname = layer_2.linear, "net.2.linear"
                act_type = "gelu_shifted"
        assert isinstance(down_proj, nn.Linear)
    elif isinstance(module, FusedSwiGLUFeedForward):
        up_proj, up_proj_rname = module.linear_1, "linear_1"
        down_proj, down_proj_rname = module.linear_2, "linear_2"
        act_type = "swish_glu"
    else:
        return None
    return FeedForwardStructLayout(
        module=module,
        act_type=act_type,
        down_proj=down_proj,
        down_proj_rname=down_proj_rname,
        **_expand_up_projections(up_proj, up_proj_rname),
    )


def _expand_up_projections(up_proj: nn.Linear, up_proj_rname: str) -> dict[str, tuple]:
    if isinstance(up_proj, SplitOutputLinear):
        return {
            "up_projs": tuple(up_proj.linears),
            "up_proj_rnames": tuple(
                f"{up_proj_rname}.linears.{index}" for index in range(len(up_proj.linears))
            ),
        }
    return {"up_projs": (up_proj,), "up_proj_rnames": (up_proj_rname,)}
