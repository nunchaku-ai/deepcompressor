# -*- coding: utf-8 -*-
"""Flux2 Klein diffusion model plugin."""

from deepcompressor.backend.nunchaku.specs import FLUX2_EXPORT_SPEC

from .base import DiffusionModelPlugin, model_plugin_registry


class Flux2KleinPlugin(DiffusionModelPlugin):
    names = (
        "flux2-klein",
        "flux2-klein-distilled",
        "flux2-klein-9b",
        "flux2-klein-9b-distilled",
    )
    family = "flux2"
    struct_kind = "flux2"
    automatic_graph_transforms = True
    export_spec = FLUX2_EXPORT_SPEC

    _graph_specs = {
        "flux2-klein": "flux2-klein.graph.yaml",
        "flux2-klein-distilled": "flux2-klein.graph.yaml",
        "flux2-klein-9b": "flux2-klein-9b.graph.yaml",
    }

    _paths = {
        "flux2-klein": "black-forest-labs/FLUX.2-klein-base-4B",
        "flux2-klein-distilled": "black-forest-labs/FLUX.2-klein-4B",
        "flux2-klein-9b": "black-forest-labs/FLUX.2-klein-base-9B",
        "flux2-klein-9b-distilled": "black-forest-labs/FLUX.2-klein-9B",
    }

    def build_device(self, cfg):
        return "cpu"

    def automatic_graph_spec_path(self, cfg):
        filename = self._graph_specs.get(cfg.name)
        return f"configs/graph/{filename}" if filename else ""

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

        from .flux import resolve_local_hf_snapshot

        path = cfg.path or self._paths.get(cfg.name)
        if not path:
            raise ValueError(f"Path for {cfg.name} is not specified.")
        if path.startswith("black-forest-labs/"):
            local_snapshot = resolve_local_hf_snapshot(path)
            if local_snapshot is not None:
                print(f"[flux2-klein] using local snapshot: {local_snapshot}", flush=True)
                path = str(local_snapshot)
        pipeline = Flux2KleinPipeline.from_pretrained(
            path, torch_dtype=dtype, local_files_only=True
        )
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )

    def model_types(self):
        from diffusers.models import Flux2Transformer2DModel

        return (Flux2Transformer2DModel,)

    def pipeline_types(self):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

        return (Flux2KleinPipeline,)

    def block_types(self):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2SingleTransformerBlock,
            Flux2TransformerBlock,
        )

        return (Flux2TransformerBlock, Flux2SingleTransformerBlock)


model_plugin_registry.register(Flux2KleinPlugin)
