# -*- coding: utf-8 -*-
"""Plugins for standard diffusers DiT pipelines."""

import dataclasses
import typing as tp
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from deepcompressor.backend.nunchaku.specs import WAN2_EXPORT_SPEC
from deepcompressor.nn.struct.base import BaseModuleStruct
from deepcompressor.utils.common import join_name

from ..nn.struct import DiffusionAttentionStruct
from .base import (
    ActivationCacheLayout,
    AttentionStructLayout,
    BlockReplayLayout,
    CachedActivation,
    CachedArgument,
    DiTModelStructLayout,
    DiffusionModelPlugin,
    FeedForwardStructLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)

_WAN_VIDEO_STREAM = CachedActivation(channels_dim=-1)

WAN_ATTENTION_CACHE_LAYOUT = ActivationCacheLayout(
    inputs={"hidden_states": _WAN_VIDEO_STREAM, "encoder_hidden_states": _WAN_VIDEO_STREAM},
    outputs=_WAN_VIDEO_STREAM,
)

WAN_BLOCK_REPLAY_LAYOUT = BlockReplayLayout(
    args=(
        ("hidden_states", CachedArgument.STREAMED),
        # Every block is given the same text stream, so it is saved rather than restreamed.
        ("encoder_hidden_states", CachedArgument.CARRIED),
        ("temb", CachedArgument.LIVE),
        ("rotary_emb", CachedArgument.LIVE),
    ),
    outputs=("hidden_states",),
    activation_kwargs=("hidden_states", "encoder_hidden_states", "temb"),
)


@dataclass(kw_only=True)
class WanAttentionStruct(DiffusionAttentionStruct):
    """WanAttention struct with special handling for add_k_proj/add_v_proj.

    WanAttention has different semantics from standard attention:
    - Self-attention (attn1): q/k/v from same input
    - Cross-attention (attn2):
      * q from hidden_states (video features)
      * k/v from encoder_hidden_states (text features)
      * add_k/add_v from image_encoder_hidden_states (image features)

    For cross-attention, projections should be grouped as:
    - q separately (attn_q_proj)
    - k/v together (attn_kv_proj)
    - add_k/add_v together (attn_add_kv_proj)

    Note: Inherits from DiffusionAttentionStruct (not AttentionStruct) to ensure proper
    smooth quantization handling in smooth_diffusion_layer.
    """

    # region relative keys
    q_proj_rkey: tp.ClassVar[str] = "q_proj"
    kv_proj_rkey: tp.ClassVar[str] = "kv_proj"
    add_kv_proj_rkey: tp.ClassVar[str] = "add_kv_proj"
    # endregion

    # Store the add projections that aren't part of the main joint attention structure
    internal_add_k_proj: nn.Linear | None = None
    internal_add_v_proj: nn.Linear | None = None
    internal_add_k_proj_rname: str = ""
    internal_add_v_proj_rname: str = ""

    # region absolute keys
    q_proj_key: str = field(init=False, repr=False)
    kv_proj_key: str = field(init=False, repr=False)
    add_kv_proj_key: str = field(init=False, repr=False)
    # endregion

    def __post_init__(self) -> None:
        super().__post_init__()
        # Initialize cross-attention specific keys
        self.q_proj_key = join_name(self.key, self.q_proj_rkey, sep="_")
        self.kv_proj_key = join_name(self.key, self.kv_proj_rkey, sep="_")
        self.add_kv_proj_key = join_name(self.key, self.add_kv_proj_rkey, sep="_")

    # region property overrides for WanAttention semantics

    @property
    def qkv_proj(self) -> list[nn.Linear]:
        """Override qkv_proj for WanAttention.

        For WanAttention cross-attention, projections come from different inputs and cannot
        be smoothed together. Return empty list to skip the default qkv_proj smooth.
        Individual projections will be handled through named_key_modules grouping.
        """
        if self.is_self_attn():
            # Self-attention: q/k/v together
            return [self.q_proj, self.k_proj, self.v_proj]
        else:
            # Cross-attention: return empty to skip qkv_proj smooth
            # Each group (q, kv, add_kv) has different inputs and needs separate smooth
            return []

    @property
    def add_qkv_proj(self) -> list[nn.Linear]:
        """Override add_qkv_proj for WanAttention.

        For WanAttention, add_k_proj/add_v_proj are stored as internal projections.
        """
        if self.is_self_attn():
            return []
        else:
            # Cross-attention: return internal add_k/add_v projections
            result = []
            if self.internal_add_k_proj is not None:
                result.append(self.internal_add_k_proj)
            if self.internal_add_v_proj is not None:
                result.append(self.internal_add_v_proj)
            return result

    # endregion

    def has_separate_kv_group(self) -> bool:
        return not self.is_self_attn()

    def is_self_attn(self) -> bool:
        """Override for WanAttention semantics.

        WanAttention self-attention: q/k/v from same input (may have internal_add_k/v_proj)
        Standard check: add_k_proj is None AND (k_proj is not None OR is_cross_attn)

        For WanAttention:
        - has internal_add_k/v_proj -> not self-attention
        - is cross-attention (module.is_cross_attention) -> not self-attention
        """
        # If has internal add projections, it's not pure self-attention
        if self.internal_add_k_proj is not None or self.internal_add_v_proj is not None:
            return False

        # Check if this is a cross-attention based on the original module
        # We stored this information during construction
        if hasattr(self.module, 'is_cross_attention') and self.module.is_cross_attention:
            return False

        # Otherwise use the standard check
        return super().is_self_attn()

    def is_cross_attn(self) -> bool:
        """Override for WanAttention semantics.

        For WanAttention, cross-attention is identified by:
        1. Has k_proj (standard cross-attention has k_proj)
        2. Does NOT have add projections (neither internal_add_k_proj nor add_k_proj)
        3. Is marked as cross-attention on the module

        This handles the case where WanAttention is used for standard cross-attention
        without additional image conditioning.
        """
        # Check if module is marked as cross-attention
        if hasattr(self.module, 'is_cross_attention') and self.module.is_cross_attention:
            # Has k_proj but no add projections -> pure cross-attention
            has_k_proj = self.k_proj is not None
            has_no_add_proj = (self.internal_add_k_proj is None) and (self.add_k_proj is None)
            if has_k_proj and has_no_add_proj:
                return True

        # Otherwise use the standard check (k_proj is None)
        return super().is_cross_attn()

    def is_joint_attn(self) -> bool:
        """Override for WanAttention semantics.

        For WanAttention, we check both internal_add_k_proj (WanAttention-specific)
        and add_k_proj (standard). A WanAttention is considered joint attention
        if it has k_proj and either internal_add_k_proj or add_k_proj.

        Standard joint attention: has both k_proj and add_k_proj
        WanAttention joint attention: has both k_proj and (internal_add_k_proj or add_k_proj)
        """
        # Check for add projections (either WanAttention-specific or standard)
        has_add_proj = (self.internal_add_k_proj is not None) or (self.add_k_proj is not None)
        has_k_proj = self.k_proj is not None

        return has_add_proj and has_k_proj

    def named_key_modules(self) -> tp.Generator[tp.Tuple[str, str, nn.Module, "BaseModuleStruct", str], None, None]:
        """Yield modules with proper grouping keys for WanAttention.

        For self-attention: q/k/v grouped as qkv_proj
        For cross-attention:
          - q separately as q_proj
          - k/v together as kv_proj
          - add_k/add_v together as add_kv_proj
        """
        if self.is_self_attn():
            # Self-attention: use standard qkv grouping
            yield from super().named_key_modules()
        else:
            # Cross-attention: separate grouping
            # Q projection separately
            yield self.q_proj_key, self.q_proj_name, self.q_proj, self, "q_proj"

            # K/V projections together
            if self.k_proj is not None:
                yield self.kv_proj_key, self.k_proj_name, self.k_proj, self, "k_proj"
            if self.v_proj is not None:
                yield self.kv_proj_key, self.v_proj_name, self.v_proj, self, "v_proj"

            # Add K/V projections together (for image conditioning)
            if self.internal_add_k_proj is not None:
                internal_add_k_name = join_name(self.name, self.internal_add_k_proj_rname)
                yield self.add_kv_proj_key, internal_add_k_name, self.internal_add_k_proj, self, "internal_add_k_proj"
            if self.internal_add_v_proj is not None:
                internal_add_v_name = join_name(self.name, self.internal_add_v_proj_rname)
                yield self.add_kv_proj_key, internal_add_v_name, self.internal_add_v_proj, self, "internal_add_v_proj"

            # Output projection
            yield self.out_proj_key, self.o_proj_name, self.o_proj, self, "o_proj"


class GenericDiTPlugin(DiffusionModelPlugin):
    names = ("pixart-sigma", "sana-*", "wan2-i2v")
    family = "dit"
    export_spec = WAN2_EXPORT_SPEC

    _paths = {
        "pixart-sigma": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "wan2-i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    }

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers import AutoPipelineForText2Image, SanaPipeline

        path = cfg.path or self._paths.get(cfg.name)
        if not path:
            raise ValueError(f"Path for {cfg.name} is not specified.")
        if cfg.name.startswith("sana-"):
            if dtype == torch.bfloat16:
                pipeline = SanaPipeline.from_pretrained(
                    path, variant="bf16", torch_dtype=dtype, use_safetensors=True
                )
                pipeline.vae.to(dtype)
                pipeline.text_encoder.to(dtype)
            else:
                pipeline = SanaPipeline.from_pretrained(path, torch_dtype=dtype)
        elif cfg.name == "wan2-i2v":
            raise NotImplementedError("wan2-i2v pipeline support is not enabled")
        else:
            pipeline = AutoPipelineForText2Image.from_pretrained(path, torch_dtype=dtype)
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )

    def model_types(self):
        from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel
        from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
        from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel
        from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel

        return (
            PixArtTransformer2DModel,
            SanaTransformer2DModel,
            SD3Transformer2DModel,
            WanTransformer3DModel,
        )

    def pipeline_types(self):
        from diffusers import PixArtAlphaPipeline, PixArtSigmaPipeline, SanaPipeline, StableDiffusion3Pipeline

        return (PixArtAlphaPipeline, PixArtSigmaPipeline, SanaPipeline, StableDiffusion3Pipeline)

    def block_types(self):
        from diffusers.models.attention import BasicTransformerBlock, JointTransformerBlock
        from diffusers.models.transformers.sana_transformer import SanaTransformerBlock
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock

        return (BasicTransformerBlock, SanaTransformerBlock, JointTransformerBlock, WanTransformerBlock)

    def attention_types(self):
        from diffusers.models.transformers.transformer_wan import WanAttention

        return (WanAttention,)

    def feed_forward_types(self):
        from diffusers.models.transformers.sana_transformer import GLUMBConv

        return (GLUMBConv,)

    def trim_calib_sample(self, module, sample):
        from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel

        if not isinstance(module, PixArtTransformer2DModel):
            return
        # PixArt pads its text embedding to a fixed length and hands the same one to every
        # sample of a batch. The loader pads it back, so only the tokens the mask keeps are
        # worth writing down.
        kwargs = sample["input_kwargs"]
        encoder_hidden_states = kwargs.pop("encoder_hidden_states")
        assert encoder_hidden_states.shape[0] == 1
        mask = kwargs.get("encoder_attention_mask", None)
        if mask is not None:
            encoder_hidden_states = encoder_hidden_states[:, : max(mask.sum(), 1)]
        kwargs["encoder_hidden_states"] = encoder_hidden_states

    def activation_cache_layout(self, module):
        from diffusers.models.transformers.transformer_wan import WanAttention

        if isinstance(module, WanAttention):
            return WAN_ATTENTION_CACHE_LAYOUT
        return super().activation_cache_layout(module)

    def block_replay_layout(self, module):
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock

        if isinstance(module, WanTransformerBlock):
            return WAN_BLOCK_REPLAY_LAYOUT
        return super().block_replay_layout(module)

    def attention_layout(self, module, *, parent=None):
        from diffusers.models.attention_processor import SanaLinearAttnProcessor2_0
        from diffusers.models.transformers.transformer_wan import WanAttention

        if isinstance(module, WanAttention):
            return self._wan_attention_layout(module)
        layout = super().attention_layout(module, parent=parent)
        if layout is not None and isinstance(module.processor, SanaLinearAttnProcessor2_0):
            return dataclasses.replace(layout, linear_attn=True)
        return layout

    @staticmethod
    def _wan_attention_layout(module) -> AttentionStructLayout:
        """Wan keeps its image-conditioning projections private to the struct.

        Exposing ``add_k_proj``/``add_v_proj`` at the framework level would classify the module
        as joint attention, but those projections read the image encoder stream rather than the
        text stream, so they are carried as internal fields instead.
        """
        from .layouts import resolve_output_projection

        internal_add_k_proj = getattr(module, "add_k_proj", None)
        internal_add_v_proj = getattr(module, "add_v_proj", None)
        output = resolve_output_projection(module)
        if output is None:
            raise RuntimeError("Wan attention must own its output projection")
        return AttentionStructLayout(
            q_proj=module.to_q,
            q_proj_rname="to_q",
            k_proj=module.to_k,
            k_proj_rname="to_k",
            v_proj=module.to_v,
            v_proj_rname="to_v",
            o_proj=output[0],
            o_proj_rname=output[1],
            struct_cls=WanAttentionStruct,
            extra_fields={
                "internal_add_k_proj": internal_add_k_proj,
                "internal_add_v_proj": internal_add_v_proj,
                "internal_add_k_proj_rname": "add_k_proj" if internal_add_k_proj is not None else "",
                "internal_add_v_proj_rname": "add_v_proj" if internal_add_v_proj is not None else "",
            },
        )

    def feed_forward_layout(self, module):
        from diffusers.models.transformers.sana_transformer import GLUMBConv

        if isinstance(module, GLUMBConv):
            return FeedForwardStructLayout(
                module=module,
                up_projs=(module.conv_inverted,),
                up_proj_rnames=("conv_inverted",),
                down_proj=module.conv_point,
                down_proj_rname="conv_point",
                act_type="silu_conv_silu_glu",
            )
        return super().feed_forward_layout(module)

    def dit_model_layout(self, module):
        from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel
        from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel
        from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel
        from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

        if isinstance(module, PixArtTransformer2DModel):
            return DiTModelStructLayout(
                input_embed=module.pos_embed,
                input_embed_rname="pos_embed",
                time_embed=module.adaln_single,
                time_embed_rname="adaln_single",
                text_embed=module.caption_projection,
                text_embed_rname="caption_projection",
                transformer_blocks=module.transformer_blocks,
                transformer_blocks_rname="transformer_blocks",
                norm_out=module.norm_out,
                norm_out_rname="norm_out",
                proj_out=module.proj_out,
                proj_out_rname="proj_out",
            )
        if isinstance(module, SanaTransformer2DModel):
            return DiTModelStructLayout(
                input_embed=module.patch_embed,
                input_embed_rname="patch_embed",
                time_embed=module.time_embed,
                time_embed_rname="time_embed",
                text_embed=module.caption_projection,
                text_embed_rname="caption_projection",
                transformer_blocks=module.transformer_blocks,
                transformer_blocks_rname="transformer_blocks",
                norm_out=module.norm_out,
                norm_out_rname="norm_out",
                proj_out=module.proj_out,
                proj_out_rname="proj_out",
            )
        if isinstance(module, SD3Transformer2DModel):
            return DiTModelStructLayout(
                input_embed=module.pos_embed,
                input_embed_rname="pos_embed",
                time_embed=module.time_text_embed,
                time_embed_rname="time_text_embed",
                text_embed=module.context_embedder,
                text_embed_rname="context_embedder",
                transformer_blocks=module.transformer_blocks,
                transformer_blocks_rname="transformer_blocks",
                norm_out=module.norm_out,
                norm_out_rname="norm_out",
                proj_out=module.proj_out,
                proj_out_rname="proj_out",
            )
        if isinstance(module, WanTransformer3DModel):
            return DiTModelStructLayout(
                input_embed=module.patch_embedding,
                input_embed_rname="patch_embedding",
                time_embed=module.condition_embedder,
                time_embed_rname="condition_embedder",
                text_embed=None,
                text_embed_rname="",
                transformer_blocks=module.blocks,
                transformer_blocks_rname="blocks",
                norm_out=module.norm_out,
                norm_out_rname="norm_out",
                proj_out=module.proj_out,
                proj_out_rname="proj_out",
            )
        return None

    def transformer_block_layout(self, module):
        from diffusers.models.attention import BasicTransformerBlock, JointTransformerBlock
        from diffusers.models.transformers.sana_transformer import SanaTransformerBlock
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock

        if isinstance(module, (BasicTransformerBlock, SanaTransformerBlock)):
            return self._single_stream_block_layout(module)
        if isinstance(module, JointTransformerBlock):
            return self._joint_block_layout(module)
        if isinstance(module, WanTransformerBlock):
            return self._wan_block_layout(module)
        return None

    @staticmethod
    def _single_stream_block_layout(module) -> TransformerBlockStructLayout:
        from diffusers.models.transformers.sana_transformer import SanaTransformerBlock

        if isinstance(module, SanaTransformerBlock):
            norm_type = add_norm_type = "ada_norm_single"
        else:
            norm_type = add_norm_type = module.norm_type
        assert module.norm1 is not None
        assert module.attn1 is not None
        pre_attn_norms, pre_attn_norm_rnames = [module.norm1], ["norm1"]
        attns, attn_rnames = [module.attn1], ["attn1"]
        pre_attn_add_norms = [module.attn1.norm_cross]
        pre_attn_add_norm_rnames = ["attn1.norm_cross"]
        if module.attn2 is not None:
            if norm_type == "ada_norm_single":
                pre_attn_norms.append(None)
                pre_attn_norm_rnames.append("")
            else:
                assert module.norm2 is not None
                pre_attn_norms.append(module.norm2)
                pre_attn_norm_rnames.append("norm2")
            attns.append(module.attn2)
            attn_rnames.append("attn2")
            pre_attn_add_norms.append(module.attn2.norm_cross)
            pre_attn_add_norm_rnames.append("attn2.norm_cross")
        if norm_type == "ada_norm_single":
            assert module.norm2 is not None
            pre_ffn_norm, pre_ffn_norm_rname = module.norm2, "norm2"
        else:
            pre_ffn_norm, pre_ffn_norm_rname = module.norm3, "" if module.norm3 is None else "norm3"
        return TransformerBlockStructLayout(
            parallel=False,
            norm_type=norm_type,
            add_norm_type=add_norm_type,
            pre_attn_norms=tuple(pre_attn_norms),
            pre_attn_norm_rnames=tuple(pre_attn_norm_rnames),
            attns=tuple(attns),
            attn_rnames=tuple(attn_rnames),
            pre_attn_add_norms=tuple(pre_attn_add_norms),
            pre_attn_add_norm_rnames=tuple(pre_attn_add_norm_rnames),
            pre_ffn_norm=pre_ffn_norm,
            pre_ffn_norm_rname=pre_ffn_norm_rname,
            ffn=module.ff,
            ffn_rname="" if module.ff is None else "ff",
        )

    @staticmethod
    def _joint_block_layout(module) -> TransformerBlockStructLayout:
        from diffusers.models.normalization import AdaLayerNormZero

        return TransformerBlockStructLayout(
            parallel=False,
            norm_type="ada_norm_zero",
            add_norm_type=(
                "ada_norm_zero" if isinstance(module.norm1_context, AdaLayerNormZero) else "ada_norm_continous"
            ),
            pre_attn_norms=(module.norm1,),
            pre_attn_norm_rnames=("norm1",),
            attns=(module.attn,),
            attn_rnames=("attn",),
            pre_attn_add_norms=(module.norm1_context,),
            pre_attn_add_norm_rnames=("norm1_context",),
            pre_ffn_norm=module.norm2,
            pre_ffn_norm_rname="norm2",
            ffn=module.ff,
            ffn_rname="ff",
            pre_add_ffn_norm=module.norm2_context,
            pre_add_ffn_norm_rname="norm2_context",
            add_ffn=module.ff_context,
            add_ffn_rname="ff_context",
        )

    @staticmethod
    def _wan_block_layout(module) -> TransformerBlockStructLayout:
        pre_attn_norms = [module.norm1]
        pre_attn_norm_rnames = ["norm1"]
        attns = [module.attn1]
        attn_rnames = ["attn1"]
        pre_attn_add_norms = [None]
        pre_attn_add_norm_rnames = [""]
        if module.attn2 is not None:
            pre_attn_norms.append(None)
            pre_attn_norm_rnames.append("")
            attns.append(module.attn2)
            attn_rnames.append("attn2")
            if isinstance(module.norm2, nn.Identity):
                pre_attn_add_norms.append(None)
                pre_attn_add_norm_rnames.append("")
            else:
                pre_attn_add_norms.append(module.norm2)
                pre_attn_add_norm_rnames.append("norm2")
        return TransformerBlockStructLayout(
            parallel=False,
            norm_type="layer_norm",
            add_norm_type="layer_norm",
            pre_attn_norms=tuple(pre_attn_norms),
            pre_attn_norm_rnames=tuple(pre_attn_norm_rnames),
            attns=tuple(attns),
            attn_rnames=tuple(attn_rnames),
            pre_attn_add_norms=tuple(pre_attn_add_norms),
            pre_attn_add_norm_rnames=tuple(pre_attn_add_norm_rnames),
            pre_ffn_norm=module.norm3,
            pre_ffn_norm_rname="norm3",
            ffn=module.ffn,
            ffn_rname="ffn",
        )


model_plugin_registry.register(GenericDiTPlugin)
