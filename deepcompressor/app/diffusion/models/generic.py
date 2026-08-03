# -*- coding: utf-8 -*-
"""Plugins for standard diffusers DiT pipelines."""

import torch

from .base import DiffusionModelPlugin, model_plugin_registry


class GenericDiTPlugin(DiffusionModelPlugin):
    names = ("pixart-sigma", "sana-*", "wan2-i2v")
    family = "dit"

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
        from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel
        from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel

        return (PixArtTransformer2DModel, SanaTransformer2DModel)

    def pipeline_types(self):
        from diffusers import PixArtAlphaPipeline, PixArtSigmaPipeline, SanaPipeline

        return (PixArtAlphaPipeline, PixArtSigmaPipeline, SanaPipeline)

    def block_types(self):
        from diffusers.models.attention import BasicTransformerBlock
        from diffusers.models.transformers.sana_transformer import SanaTransformerBlock

        return (BasicTransformerBlock, SanaTransformerBlock)


model_plugin_registry.register(GenericDiTPlugin)
