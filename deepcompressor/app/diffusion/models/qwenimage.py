# -*- coding: utf-8 -*-
"""QwenImage diffusion model plugin."""

import dataclasses

from deepcompressor.backend.nunchaku.specs import QWENIMAGE_EXPORT_SPEC

from .base import (
    DiffusionModelPlugin,
    DiTModelStructLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)


class QwenImagePlugin(DiffusionModelPlugin):
    names = ("qwenimage*",)
    family = "qwenimage"
    export_spec = QWENIMAGE_EXPORT_SPEC

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from ..qwenimage import QwenImagePipelineWithSeqLen

        pipeline = QwenImagePipelineWithSeqLen.from_pretrained(cfg.path or "Qwen/Qwen-Image", torch_dtype=dtype)
        return self.finalize_pipeline(pipeline, cfg, device=device, apply_patches=apply_patches)

    def model_types(self):
        from diffusers.models import QwenImageTransformer2DModel

        return (QwenImageTransformer2DModel,)

    def pipeline_types(self):
        from ..qwenimage import QwenImagePipelineWithSeqLen

        return (QwenImagePipelineWithSeqLen,)

    def prepare_calib_inputs(self, model, batch):
        return {**batch, "target_seq_len": 64}

    def block_types(self):
        from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

        return (QwenImageTransformerBlock,)

    def attention_layout(self, module, *, parent=None):
        # QwenImage applies a rotary embedding to q and k. Nothing probes for that — the plugin is
        # asked — and the layout defaults to saying there is none, which reaches the smoothing
        # calibrator as a claim that q and k are unrotated.
        layout = super().attention_layout(module, parent=parent)
        return dataclasses.replace(layout, with_rope=True) if layout is not None else None

    def transformer_block_layout(self, module):
        return TransformerBlockStructLayout(
            parallel=False,
            norm_type="layer_norm",
            add_norm_type="layer_norm",
            pre_attn_norms=(module.img_norm1,),
            pre_attn_norm_rnames=("img_norm1",),
            attns=(module.attn,),
            attn_rnames=("attn",),
            pre_attn_add_norms=(module.txt_norm1,),
            pre_attn_add_norm_rnames=("txt_norm1",),
            pre_ffn_norm=module.img_norm2,
            pre_ffn_norm_rname="img_norm2",
            ffn=module.img_mlp,
            ffn_rname="img_mlp",
            pre_add_ffn_norm=module.txt_norm2,
            pre_add_ffn_norm_rname="txt_norm2",
            add_ffn=module.txt_mlp,
            add_ffn_rname="txt_mlp",
            mod=module.img_mod,
            mod_rname="img_mod",
            add_mod=module.txt_mod,
            add_mod_rname="txt_mod",
        )

    def dit_model_layout(self, module):
        return DiTModelStructLayout(
            input_embed=module.img_in,
            input_embed_rname="img_in",
            time_embed=module.time_text_embed,
            time_embed_rname="time_text_embed",
            text_embed=module.txt_in,
            text_embed_rname="txt_in",
            text_norm=getattr(module, "txt_norm", None),
            text_norm_rname="txt_norm" if getattr(module, "txt_norm", None) is not None else "",
            transformer_blocks=module.transformer_blocks,
            transformer_blocks_rname="transformer_blocks",
            norm_out=module.norm_out,
            norm_out_rname="norm_out",
            proj_out=module.proj_out,
            proj_out_rname="proj_out",
        )


model_plugin_registry.register(QwenImagePlugin)
