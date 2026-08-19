# -*- coding: utf-8 -*-
"""Stable Diffusion UNet plugin: SD 1.5, SDXL and SDXL-Turbo.

The UNet families predate the plugin system and their structure never left the core:
``UNetStruct`` and the block factories are registered in ``nn/struct.py`` for
``UNet2DConditionModel`` and the SD pipelines directly. This plugin declares no layouts --
the core's own routing already describes a UNet, and factory binding is first-claim-wins,
so the types declared here serve model-to-plugin resolution without touching it. What was
missing was only the front door: a name that resolves to a build, and the default
checkpoint each name means.
"""

from .base import DiffusionModelPlugin, model_plugin_registry

_DEFAULT_PATHS = {
    # runwayml/stable-diffusion-v1-5 was taken down; this is the maintained mirror.
    "sd1.5": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sdxl-turbo": "stabilityai/sdxl-turbo",
}


class SDUNetPlugin(DiffusionModelPlugin):
    names = ("sd1.5", "sd1.5-*", "sdxl", "sdxl-*", "stable-diffusion-*")
    family = "sd-unet"

    def model_types(self):
        from diffusers import UNet2DConditionModel

        return (UNet2DConditionModel,)

    def pipeline_types(self):
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

        return (StableDiffusionPipeline, StableDiffusionXLPipeline)

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers import AutoPipelineForText2Image

        path = cfg.path or _DEFAULT_PATHS.get(cfg.name, "")
        if not path:
            raise ValueError(
                f"pipeline.path is not set and {cfg.name!r} has no default checkpoint; "
                f"the known names are {sorted(_DEFAULT_PATHS)}"
            )
        pipeline = AutoPipelineForText2Image.from_pretrained(path, torch_dtype=dtype)
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )


model_plugin_registry.register(SDUNetPlugin)
