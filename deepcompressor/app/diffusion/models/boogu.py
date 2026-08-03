# -*- coding: utf-8 -*-
"""Optional Boogu-Image diffusion model plugin."""

import sys
from pathlib import Path

from deepcompressor.backend.nunchaku.specs import BOOGU_EXPORT_SPEC

from .base import DiffusionModelPlugin, model_plugin_registry


class BooguPlugin(DiffusionModelPlugin):
    names = ("boogu-image-*",)
    family = "boogu"
    struct_kind = "boogu"
    automatic_graph_transforms = True
    export_spec = BOOGU_EXPORT_SPEC

    @staticmethod
    def _ensure_importable() -> None:
        repo_root = Path(__file__).resolve().parents[4]
        boogu_root = repo_root / "Boogu-Image"
        if boogu_root.is_dir() and str(boogu_root) not in sys.path:
            sys.path.insert(0, str(boogu_root))

    def check_requirements(self) -> None:
        self._ensure_importable()
        super().check_requirements()

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        self._ensure_importable()
        from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel

        path = cfg.path or "Boogu/Boogu-Image-0.1-Edit-Turbo"
        model = BooguImageTransformer2DModel.from_pretrained(
            path, subfolder="transformer", torch_dtype=dtype, local_files_only=True
        )
        model.requires_grad_(False).eval()
        return self.finalize_pipeline(
            model, cfg, device=device, apply_patches=apply_patches
        )

    def build_calib_dataset(self, cfg):
        from .boogu_calib import get_dataset

        return get_dataset(cfg.data_path, cfg.images_path, max_dataset_size=cfg.num_samples)

    def collect_calib_samples(self, config, collect_config, dataset):
        from .boogu_calib import collect

        collect(config, collect_config, dataset)
        return True

    def model_types(self):
        self._ensure_importable()
        try:
            from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel
        except ImportError:
            return ()
        return (BooguImageTransformer2DModel,)

    def block_types(self):
        self._ensure_importable()
        try:
            from boogu.models.transformers.transformer_boogu import (
                BooguImageContextRefinerTransformerBlock,
                BooguImageDoubleStreamTransformerBlock,
                BooguImageNoiseRefinerTransformerBlock,
                BooguImageRefImgRefinerTransformerBlock,
                BooguImageSingleStreamTransformerBlock,
                BooguImageTransformerBlock,
            )
        except ImportError:
            return ()
        return (
            BooguImageTransformerBlock,
            BooguImageNoiseRefinerTransformerBlock,
            BooguImageRefImgRefinerTransformerBlock,
            BooguImageContextRefinerTransformerBlock,
            BooguImageSingleStreamTransformerBlock,
            BooguImageDoubleStreamTransformerBlock,
        )


model_plugin_registry.register(BooguPlugin)
