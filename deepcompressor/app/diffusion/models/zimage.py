# -*- coding: utf-8 -*-
"""Z-Image plugin.

Z-Image is a single-stream DiT with three stacks of one block shape: ``noise_refiner``
prepares the image tokens and ``context_refiner`` the caption tokens, in parallel, before
both streams are concatenated and run through the main ``layers`` stack. The struct
vocabulary has room for two stacks, so the main stack is quantized and the two refiners are
declared as extras: visible, named, and kept at the role table's precision for embeds
rather than silently skipped. Folding the refiners into calibration takes the N-stack
struct generalization, not a bigger plugin.

The feed-forward is a SwiGLU written out by hand -- ``w1`` gates, ``w3`` lifts, ``w2``
brings it back down -- so its layout is declared here: the default only recognizes the
stock diffusers containers, and these names carry no hint of their roles.
"""

import typing as tp

import torch.nn as nn

from .base import (
    AttentionStructLayout,
    BlockReplayLayout,
    CachedArgument,
    DiffusionModelPlugin,
    DiTModelStructLayout,
    ExtraModuleLayout,
    FeedForwardStructLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)


class ZImagePlugin(DiffusionModelPlugin):
    names = ("z-image-*", "zimage-*")
    family = "zimage"

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers import ZImagePipeline

        if not cfg.path:
            raise ValueError("Z-Image requires pipeline.path")
        pipeline = ZImagePipeline.from_pretrained(cfg.path, torch_dtype=dtype)
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )

    def model_types(self):
        from diffusers import ZImageTransformer2DModel

        return (ZImageTransformer2DModel,)

    def pipeline_types(self):
        from diffusers import ZImagePipeline

        return (ZImagePipeline,)

    def block_types(self):
        from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

        return (ZImageTransformerBlock,)

    def feed_forward_types(self):
        from diffusers.models.transformers.transformer_z_image import FeedForward

        return (FeedForward,)

    def dit_model_layout(self, module):
        if not isinstance(module, self.model_types()):
            return None
        return DiTModelStructLayout(
            # Both embed dicts are keyed by patch configuration ("2-1"); the dict is handed
            # over whole so every configuration's projection is named, not just today's.
            input_embed=module.all_x_embedder,
            input_embed_rname="all_x_embedder",
            time_embed=module.t_embedder,
            time_embed_rname="t_embedder",
            text_embed=module.cap_embedder,
            text_embed_rname="cap_embedder",
            transformer_blocks=module.layers,
            transformer_blocks_rname="layers",
            norm_out=None,
            norm_out_rname="",
            proj_out=module.all_final_layer,
            proj_out_rname="all_final_layer",
            extras=(
                ExtraModuleLayout(module.noise_refiner, "noise_refiner", "input_embed"),
                ExtraModuleLayout(module.context_refiner, "context_refiner", "input_embed"),
            ),
        )

    def transformer_block_layout(self, module):
        from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

        if not isinstance(module, ZImageTransformerBlock):
            return None
        return TransformerBlockStructLayout(
            parallel=False,
            norm_type="rms_norm",
            add_norm_type="rms_norm",
            pre_attn_norms=(module.attention_norm1,),
            pre_attn_norm_rnames=("attention_norm1",),
            attns=(module.attention,),
            attn_rnames=("attention",),
            pre_attn_add_norms=(),
            pre_attn_add_norm_rnames=(),
            pre_ffn_norm=module.ffn_norm1,
            pre_ffn_norm_rname="ffn_norm1",
            ffn=module.feed_forward,
            ffn_rname="feed_forward",
            # The context refiner is built without modulation; only declare it where it exists.
            **(
                {"mod": module.adaLN_modulation, "mod_rname": "adaLN_modulation"}
                if getattr(module, "modulation", False)
                else {}
            ),
        )

    def feed_forward_layout(self, module):
        from diffusers.models.transformers.transformer_z_image import FeedForward

        if not isinstance(module, FeedForward):
            return super().feed_forward_layout(module)
        return FeedForwardStructLayout(
            module=module,
            up_projs=(module.w1, module.w3),
            up_proj_rnames=("w1", "w3"),
            down_proj=module.w2,
            down_proj_rname="w2",
            act_type="swish_glu",
        )

    def attention_layout(self, module, *, parent: tp.Any = None):
        import dataclasses

        layout = super().attention_layout(module, parent=parent)
        if layout is None:
            return None
        # Rotary embeddings (freqs_cis) are applied to q and k inside the processor.
        return dataclasses.replace(layout, with_rope=True)

    def block_replay_layout(self, module):
        from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

        if not isinstance(module, ZImageTransformerBlock):
            return super().block_replay_layout(module)
        # forward(x, attn_mask, freqs_cis, adaln_input=None, ...): the stream is x; the
        # mask, the rotary table and the modulation input repeat block to block.
        return BlockReplayLayout(
            args=(
                ("x", CachedArgument.STREAMED),
                ("attn_mask", CachedArgument.CARRIED),
                ("freqs_cis", CachedArgument.CARRIED),
                ("adaln_input", CachedArgument.CARRIED),
            ),
            outputs=("x",),
        )


model_plugin_registry.register(ZImagePlugin)
