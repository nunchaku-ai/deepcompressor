# -*- coding: utf-8 -*-
"""MiniMax-H3 omni transformer plugin.

H3 generates audio-synchronised video from one packed sequence carrying all three modalities. What
makes it unusual for this codebase is that the modalities are *not* separate streams: the attention
and the feed-forward hold no modality-specific structure at all, so a block is plain single-stream
and there is nothing for the ``add_*`` roles to point at. What is per-modality lives in two places
only -- the input and output projections, and the AdaLN table.

That table is the other thing worth naming. ``adaln_proj.linear`` projects the time embedding to
``6 * hidden_size * 3`` -- six modulation terms for each of the three modalities -- which at 2688 x
96768 is roughly 260M parameters in every one of the 50 blocks, about 13B of the model's 33B. It is
by far the largest weight here and it is not an attention or feed-forward projection, so it reaches
quantization through the ``transformer_mod`` role, the same one QwenImage uses for modulation kept
outside the norms.

The token refiner is a second, shorter stack of the same shape. Its blocks carry no AdaLN, and the
model layout reports them alongside the main blocks so their projections are not skipped.
"""

import typing as tp

import torch.nn as nn

from .base import (
    DiffusionModelPlugin,
    DiTModelStructLayout,
    ExtraModuleLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)

__all__ = ["MiniMaxH3Plugin"]


class MiniMaxH3Plugin(DiffusionModelPlugin):
    names = ("minimax-h3*",)
    family = "minimax-h3"

    def default_task(self, name: str) -> str:
        return "text-to-video"

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers import DiffusionPipeline

        pipeline = DiffusionPipeline.from_pretrained(cfg.path or "MiniMaxAI/MiniMax-H3", torch_dtype=dtype)
        return self.finalize_pipeline(pipeline, cfg, device=device, apply_patches=apply_patches)

    def model_types(self) -> tuple[type[nn.Module], ...]:
        from diffusers.models import MiniMaxH3Transformer3DModel

        return (MiniMaxH3Transformer3DModel,)

    def block_types(self) -> tuple[type[nn.Module], ...]:
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3TokenRefinerBlock,
            MiniMaxH3TransformerBlock,
        )

        return (MiniMaxH3TransformerBlock, MiniMaxH3TokenRefinerBlock)

    def attention_types(self) -> tuple[type[nn.Module], ...]:
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

        return (MiniMaxH3Attention,)

    def dit_model_layout(self, module):
        if not isinstance(module, self.model_types()):
            return None
        return DiTModelStructLayout(
            input_embed=module.proj_in,
            input_embed_rname="proj_in",
            time_embed=module.time_embedder,
            time_embed_rname="time_embedder",
            text_embed=module.context_embedder,
            text_embed_rname="context_embedder",
            transformer_blocks=module.transformer_blocks,
            transformer_blocks_rname="transformer_blocks",
            # The refiner is a second stack of the same block shape. Reporting it as the single-block
            # family is what keeps its attention and feed-forward projections from being skipped.
            single_transformer_blocks=module.token_refiner.refiner_blocks,
            single_transformer_blocks_rname="token_refiner.refiner_blocks",
            norm_out=module.norm_out,
            norm_out_rname="norm_out",
            proj_out=module.proj_out,
            proj_out_rname="proj_out",
            # Audio enters and leaves through projections of its own. They take the same role keys
            # as their video counterparts, so the role table treats both modalities alike.
            extras=(
                ExtraModuleLayout(module.audio_proj_in, "audio_proj_in", "input_embed"),
                ExtraModuleLayout(module.audio_proj_out, "audio_proj_out", "output_embed", post=True),
            ),
        )

    def transformer_block_layout(self, module):
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3TokenRefinerBlock,
            MiniMaxH3TransformerBlock,
        )

        if isinstance(module, MiniMaxH3TransformerBlock):
            return TransformerBlockStructLayout(
                parallel=False,
                norm_type="rms_norm",
                add_norm_type="rms_norm",
                pre_attn_norms=(module.norm1,),
                pre_attn_norm_rnames=("norm1",),
                attns=(module.attn,),
                attn_rnames=("attn",),
                pre_attn_add_norms=(),
                pre_attn_add_norm_rnames=(),
                pre_ffn_norm=module.norm2,
                pre_ffn_norm_rname="norm2",
                ffn=module.ff,
                ffn_rname="ff",
                # `adaln_proj` sits outside the norms and holds most of the model's parameters.
                mod=module.adaln_proj,
                mod_rname="adaln_proj",
            )
        if isinstance(module, MiniMaxH3TokenRefinerBlock):
            return TransformerBlockStructLayout(
                parallel=False,
                norm_type="rms_norm",
                add_norm_type="rms_norm",
                pre_attn_norms=(module.norm1,),
                pre_attn_norm_rnames=("norm1",),
                attns=(module.attn,),
                attn_rnames=("attn",),
                pre_attn_add_norms=(),
                pre_attn_add_norm_rnames=(),
                pre_ffn_norm=module.norm2,
                pre_ffn_norm_rname="norm2",
                ffn=module.ff,
                ffn_rname="ff",
            )
        return None

    def attention_layout(self, module, *, parent: tp.Any = None):
        import dataclasses

        layout = super().attention_layout(module, parent=parent)
        if layout is None:
            return None
        # Three-dimensional MM-RoPE is applied to q and k. Nothing probes for that.
        return dataclasses.replace(layout, with_rope=True)


model_plugin_registry.register(MiniMaxH3Plugin)
