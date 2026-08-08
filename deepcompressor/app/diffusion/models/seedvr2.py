# -*- coding: utf-8 -*-
"""SeedVR2 NaDiT video restoration plugin.

SeedVR2 is a native-resolution video model: the denoiser is fed one packed sequence of video tokens
plus one of text tokens, with a ``(b, 3)`` shape tensor saying how to unflatten each sample, rather
than a fixed latent grid.

Two things about its layout are worth stating up front, because neither is visible from the module
names alone.

*Every stream sits behind an* ``MMModule``. What would be one ``nn.Linear`` in a single-stream model
is here a wrapper holding either ``.vid`` and ``.txt`` — a projection per stream — or a single
``.all`` shared by both. The plugin reaches through the wrapper so that the ordinary dual-stream
structs apply: ``vid`` is the main stream and ``txt`` is the context stream, exactly the roles that
``attn_qkv_proj`` and ``attn_add_qkv_proj`` already name.

*One block class covers both shapes.* ``mm_layers`` in the model configuration says how many of the
``num_layers`` blocks keep the streams apart; for the 3B checkpoint that is the first 10 of 32. The
remaining 22 are the same ``NaMMSRTransformerBlock`` class with ``.all`` instead of ``.vid``/``.txt``,
so the block layout has to read the wrapper rather than the type to know which it is looking at.
"""

import os
import sys
import typing as tp

import torch.nn as nn

from .base import (
    AttentionStructLayout,
    DiffusionModelPlugin,
    DiTModelStructLayout,
    FeedForwardStructLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)

__all__ = ["SeedVR2Plugin"]

#: Where the SeedVR upstream checkout lives. It is not a package on PyPI and not vendored here, so
#: the path is configuration rather than an import.
SEEDVR2_ROOT_ENV = "SEEDVR2_ROOT"
SEEDVR2_DEFAULT_ROOTS = (
    "/root/seedvr2-video-optimize/SeedVR",
    "/home/truesight/SeedVR",
)


def _stream_names(wrapper: nn.Module) -> tuple[str, ...]:
    """Which streams an ``MMModule`` holds: ``("vid", "txt")`` when split, ``("all",)`` when shared."""
    if wrapper is None:
        return ()
    if hasattr(wrapper, "vid") and hasattr(wrapper, "txt"):
        return ("vid", "txt")
    if hasattr(wrapper, "all"):
        return ("all",)
    return ()


def _stream(wrapper: nn.Module, name: str) -> nn.Module | None:
    return getattr(wrapper, name, None) if wrapper is not None else None


class SeedVR2Plugin(DiffusionModelPlugin):
    names = ("seedvr2-*",)
    family = "seedvr2"

    @staticmethod
    def _ensure_importable() -> None:
        roots = [os.environ[SEEDVR2_ROOT_ENV]] if os.environ.get(SEEDVR2_ROOT_ENV) else list(SEEDVR2_DEFAULT_ROOTS)
        for root in roots:
            if os.path.isdir(root) and root not in sys.path:
                sys.path.insert(0, root)
                return

    def check_requirements(self) -> None:
        self._ensure_importable()
        super().check_requirements()

    def default_task(self, name: str) -> str:
        return "video-to-video"

    # -- types -------------------------------------------------------------------------------

    def model_types(self) -> tuple[type[nn.Module], ...]:
        self._ensure_importable()
        try:
            from models.dit_v2.nadit import NaDiT
        except ImportError:
            return ()
        return (NaDiT,)

    def block_types(self) -> tuple[type[nn.Module], ...]:
        self._ensure_importable()
        try:
            from models.dit_v2.nablocks.mmsr_block import NaMMSRTransformerBlock
        except ImportError:
            return ()
        return (NaMMSRTransformerBlock,)

    def attention_types(self) -> tuple[type[nn.Module], ...]:
        self._ensure_importable()
        try:
            from models.dit_v2.nablocks.attention.mmattn import NaSwinAttention
        except ImportError:
            return ()
        return (NaSwinAttention,)

    def feed_forward_types(self) -> tuple[type[nn.Module], ...]:
        self._ensure_importable()
        try:
            from models.dit_v2.mlp import SwiGLUMLP
        except ImportError:
            return ()
        return (SwiGLUMLP,)

    # -- layouts -----------------------------------------------------------------------------

    def dit_model_layout(self, module):
        if not isinstance(module, self.model_types() or ()):
            return None
        # `vid_in` and `vid_out` are patchify wrappers; the weight is the `proj` inside each.
        return DiTModelStructLayout(
            input_embed=module.vid_in.proj,
            input_embed_rname="vid_in.proj",
            time_embed=module.emb_in,
            time_embed_rname="emb_in",
            text_embed=module.txt_in,
            text_embed_rname="txt_in",
            transformer_blocks=module.blocks,
            transformer_blocks_rname="blocks",
            norm_out=getattr(module, "vid_out_norm", None),
            norm_out_rname="vid_out_norm" if getattr(module, "vid_out_norm", None) is not None else "",
            proj_out=module.vid_out.proj,
            proj_out_rname="vid_out.proj",
        )

    def transformer_block_layout(self, module):
        if not isinstance(module, self.block_types() or ()):
            return None
        streams = _stream_names(module.attn_norm)
        if not streams:
            raise TypeError(f"SeedVR2 block has an unrecognised MMModule layout: {type(module.attn_norm)}")
        main = streams[0]
        context = streams[1] if len(streams) > 1 else None

        def pair(wrapper_name: str, stream: str | None) -> tuple[nn.Module | None, str]:
            if stream is None:
                return None, ""
            wrapper = getattr(module, wrapper_name)
            return _stream(wrapper, stream), f"{wrapper_name}.{stream}"

        pre_attn_norm, pre_attn_norm_rname = pair("attn_norm", main)
        pre_attn_add_norm, pre_attn_add_norm_rname = pair("attn_norm", context)
        pre_ffn_norm, pre_ffn_norm_rname = pair("mlp_norm", main)
        pre_add_ffn_norm, pre_add_ffn_norm_rname = pair("mlp_norm", context)
        ffn, ffn_rname = pair("mlp", main)
        add_ffn, add_ffn_rname = pair("mlp", context)
        return TransformerBlockStructLayout(
            parallel=False,
            norm_type="rms_norm",
            add_norm_type="rms_norm",
            pre_attn_norms=(pre_attn_norm,),
            pre_attn_norm_rnames=(pre_attn_norm_rname,),
            attns=(module.attn,),
            attn_rnames=("attn",),
            pre_attn_add_norms=(pre_attn_add_norm,) if context else (),
            pre_attn_add_norm_rnames=(pre_attn_add_norm_rname,) if context else (),
            pre_ffn_norm=pre_ffn_norm,
            pre_ffn_norm_rname=pre_ffn_norm_rname,
            ffn=ffn,
            ffn_rname=ffn_rname,
            pre_add_ffn_norm=pre_add_ffn_norm,
            pre_add_ffn_norm_rname=pre_add_ffn_norm_rname,
            add_ffn=add_ffn,
            add_ffn_rname=add_ffn_rname,
        )
        # `ada` is deliberately not reported as the block's modulation. It is an `AdaSingle`, which
        # holds a learned table and no projection of its own — the modulation weight is `emb_in`,
        # hoisted to the model. There is nothing under it for a scale to attach to.

    def attention_layout(self, module, *, parent=None):
        if not isinstance(module, self.attention_types() or ()):
            return super().attention_layout(module, parent=parent)
        streams = _stream_names(module.proj_qkv)
        if not streams:
            raise TypeError(f"SeedVR2 attention has an unrecognised MMModule layout: {type(module.proj_qkv)}")
        main = streams[0]
        context = streams[1] if len(streams) > 1 else None
        # `proj_qkv` is one Linear per stream of width 3 * dim, so q, k and v already share a weight
        # and an input scale before any transform of ours runs.
        return AttentionStructLayout(
            q_proj=_stream(module.proj_qkv, main),
            q_proj_rname=f"proj_qkv.{main}",
            o_proj=_stream(module.proj_out, main),
            o_proj_rname=f"proj_out.{main}",
            add_q_proj=_stream(module.proj_qkv, context) if context else None,
            add_q_proj_rname=f"proj_qkv.{context}" if context else "",
            add_o_proj=_stream(module.proj_out, context) if context else None,
            add_o_proj_rname=f"proj_out.{context}" if context else "",
            fused_qkv_proj=_stream(module.proj_qkv, main),
            fused_qkv_proj_rname=f"proj_qkv.{main}",
            fused_add_qkv_proj=_stream(module.proj_qkv, context) if context else None,
            fused_add_qkv_proj_rname=f"proj_qkv.{context}" if context else "",
            with_rope=True,
            # NaSwinAttention stores `head_dim` and no head count, so the count has to be derived.
            # The projection is 3 * inner_size wide because q, k and v share it.
            head_size=module.head_dim,
            num_query_heads=_stream(module.proj_qkv, main).weight.shape[0] // (3 * module.head_dim),
            with_qk_norm=getattr(module, "norm_q", None) is not None,
        )

    def feed_forward_layout(self, module):
        if not isinstance(module, self.feed_forward_types() or ()):
            return super().feed_forward_layout(module)
        # SwiGLU keeps the gate and the value as two separate projections reading one input, so both
        # are up projections and they share a smoothing scale.
        return FeedForwardStructLayout(
            module=module,
            up_projs=(module.proj_in_gate, module.proj_in),
            up_proj_rnames=("proj_in_gate", "proj_in"),
            down_proj=module.proj_out,
            down_proj_rname="proj_out",
            act_type="swish_glu",
        )

    # -- pipeline ----------------------------------------------------------------------------

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        raise NotImplementedError(
            "SeedVR2 has no pipeline builder yet: the checkpoint is a bare DiT state dict rather "
            "than a diffusers pipeline, so loading it needs the SeedVR config resolver. Build the "
            "model yourself and use the struct layouts, as tools/diffusion/seedvr2_outline.py does."
        )

    def extract_model(self, pipeline: tp.Any) -> nn.Module:
        return pipeline


model_plugin_registry.register(SeedVR2Plugin)
