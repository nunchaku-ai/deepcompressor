# -*- coding: utf-8 -*-
"""Z-Image plugin used as the new-model integration dry run."""

from .base import DiffusionModelPlugin, model_plugin_registry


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


model_plugin_registry.register(ZImagePlugin)
