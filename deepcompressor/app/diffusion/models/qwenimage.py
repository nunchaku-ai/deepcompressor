# -*- coding: utf-8 -*-
"""QwenImage diffusion model plugin."""

from deepcompressor.backend.nunchaku.specs import QWENIMAGE_EXPORT_SPEC

from .base import DiffusionModelPlugin, model_plugin_registry


class QwenImagePlugin(DiffusionModelPlugin):
    names = ("qwenimage*",)
    family = "qwenimage"
    export_spec = QWENIMAGE_EXPORT_SPEC

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from ..qwenimage import QwenImagePipelineWithSeqLen

        pipeline = QwenImagePipelineWithSeqLen.from_pretrained(
            cfg.path or "Qwen/Qwen-Image", torch_dtype=dtype
        )
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )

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


model_plugin_registry.register(QwenImagePlugin)
