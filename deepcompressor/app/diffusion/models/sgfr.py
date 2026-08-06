# -*- coding: utf-8 -*-
"""StrongGlassReflectionRemoval transformer-only diffusion plugin."""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch
from dataclasses import dataclass
from omniconfig import configclass
from torch import nn

from deepcompressor.utils.common import hash_str_to_int, tree_map

from .base import DiffusionModelPlugin, model_plugin_registry


@configclass
@dataclass
class SgfrCollectOptions:
    """What drawing calibration samples from SGFR needs to be told, and no other model does.

    Args:
        model_root (`str`, *optional*, defaults to `""`):
            Where SGFR's weights live, or `""` to use the checkout's own models directory.
        klein_cache_dir (`str`, *optional*, defaults to `""`):
            The Klein snapshot SGFR resolves its base model from, or `""` to locate it.
        classifier (`bool`, *optional*, defaults to `False`):
            Whether to load the reflection classifier stage.
        mask_fusion (`bool`, *optional*, defaults to `False`):
            Whether to load the mask fusion stage.
        merge_lora (`bool`, *optional*, defaults to `True`):
            Whether to fold the LoRA into the weights before collecting, as inference does.
    """

    model_root: str = ""
    klein_cache_dir: str = ""
    classifier: bool = False
    mask_fusion: bool = False
    merge_lora: bool = True

REPO_ROOT = Path(__file__).resolve().parents[4]
SGFR_PIPELINE_PATH = REPO_ROOT / "strongglassreflectionremoval" / "src" / "glass_removal_pipeline.py"
SGFR_PROJECT_ROOT = SGFR_PIPELINE_PATH.parent.parent
SGFR_MODELS_DIR = SGFR_PROJECT_ROOT / "models"
KLEIN_CACHE_NAME = "models--black-forest-labs--FLUX.2-klein-9B"
SGFR_KLEIN_CACHE_DIR = SGFR_MODELS_DIR / KLEIN_CACHE_NAME
DEFAULT_KLEIN_CACHE_DIR = Path("/root/models--black-forest-labs--FLUX.2-klein-9B")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _bool_env(value: bool) -> str:
    return "1" if value else "0"


def prepare_sgfr_import(klein_cache_dir: Path) -> None:
    """Make SGFR's import-time snapshot resolver see the configured Klein cache."""
    if not SGFR_PIPELINE_PATH.is_file():
        raise FileNotFoundError(f"SGFR pipeline not found: {SGFR_PIPELINE_PATH}")
    if not klein_cache_dir.is_dir():
        raise FileNotFoundError(f"Klein cache dir not found: {klein_cache_dir}")

    SGFR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if SGFR_KLEIN_CACHE_DIR.exists() or SGFR_KLEIN_CACHE_DIR.is_symlink():
        if SGFR_KLEIN_CACHE_DIR.resolve() == klein_cache_dir.resolve():
            return
        raise FileExistsError(
            f"{SGFR_KLEIN_CACHE_DIR} already exists and does not point to {klein_cache_dir}"
        )
    SGFR_KLEIN_CACHE_DIR.symlink_to(klein_cache_dir, target_is_directory=True)


def load_sgfr_module(
    *,
    model_root: str | os.PathLike[str] = SGFR_MODELS_DIR,
    klein_cache_dir: str | os.PathLike[str] = DEFAULT_KLEIN_CACHE_DIR,
    classifier: bool = False,
    mask_fusion: bool = False,
):
    model_root_path = Path(model_root).expanduser().resolve()
    klein_cache_path = Path(klein_cache_dir).expanduser().resolve()
    prepare_sgfr_import(klein_cache_path)

    os.environ["CLASSIFIER"] = _bool_env(classifier)
    os.environ["MASK_FUSION"] = _bool_env(mask_fusion)
    module_name = "sgfr_glass_removal_pipeline"
    if module_name in sys.modules:
        sgfr = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, SGFR_PIPELINE_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load SGFR pipeline from {SGFR_PIPELINE_PATH}")
        sgfr = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = sgfr
        spec.loader.exec_module(sgfr)

    weights_dir = model_root_path / "weights"
    sgfr.MODELS_DIR = model_root_path
    sgfr.WEIGHTS_DIR = weights_dir
    sgfr.KLEIN_HF_DIR = klein_cache_path
    sgfr.MODEL_PATH = sgfr._resolve_klein_snapshot()
    sgfr.BASE_LORA_PATH = weights_dir / "exp4_v2_multibucket_lora_final.safetensors"
    sgfr.DISTILL_STAGE1_LORA_PATH = weights_dir / "distill_stage1_4to2_lora_final.safetensors"
    sgfr.DISTILL_STAGE2_LORA_PATH = weights_dir / "distill_stage2_2to1_lora_final.safetensors"
    sgfr.CLASSIFIER_CHECKPOINT_PATH = weights_dir / "glass_classifier_010000_net_g.ckpt"
    sgfr.GLASS_SEGMENT_CHECKPOINT_PATH = weights_dir / "glass_segmenter_dinov3_convnext_008500_net_g.ckpt"
    sgfr.DINOV3_CONVNEXT_BACKBONE_PATH = weights_dir / "dinov3_convnext_tiny_lvd1689m.safetensors"
    sgfr.PROMPT_EMBED_CACHE_PATH = weights_dir / "prompt_embeds.pt"
    sgfr.LORA_PROFILES = {
        "distill_1step": sgfr.LoraProfile(
            specs=(
                sgfr.LoraSpec(name="base", path=sgfr.BASE_LORA_PATH, rank=128, alpha=128),
                sgfr.LoraSpec(name="distill1", path=sgfr.DISTILL_STAGE1_LORA_PATH, rank=256, alpha=256),
                sgfr.LoraSpec(name="distill2", path=sgfr.DISTILL_STAGE2_LORA_PATH, rank=256, alpha=256),
            ),
            default_steps=1,
        ),
    }
    sgfr.CLASSIFIER_ENABLED = classifier
    sgfr.MASK_FUSION_ENABLED = mask_fusion
    sgfr._runtime = None
    sgfr._prompt_cache.clear()
    return sgfr


def merge_and_unload_lora(model: nn.Module, sgfr) -> None:
    adapter_names = [spec.name for spec in sgfr.LORA_PROFILES["distill_1step"].specs]
    model.fuse_lora(adapter_names=adapter_names)
    model.unload_lora()


def load_sgfr_transformer(sgfr, *, device: str | torch.device, dtype: torch.dtype) -> nn.Module:
    from diffusers import Flux2Transformer2DModel
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file

    profile_name, profile = sgfr.resolve_profile("distill_1step")
    for lora_spec in profile.specs:
        if not lora_spec.path.exists():
            raise FileNotFoundError(
                f"LoRA '{lora_spec.name}' weights missing: {lora_spec.path} (profile={profile_name})"
            )

    transformer = Flux2Transformer2DModel.from_pretrained(
        sgfr.MODEL_PATH.as_posix(),
        subfolder="transformer",
        local_files_only=True,
        torch_dtype=dtype,
    )
    transformer.requires_grad_(False)
    for lora_spec in profile.specs:
        lora_config = LoraConfig(
            r=lora_spec.rank,
            lora_alpha=lora_spec.alpha,
            init_lora_weights="gaussian",
            target_modules=list(lora_spec.target_modules),
        )
        transformer.add_adapter(lora_config, adapter_name=lora_spec.name)
        state = load_file(lora_spec.path.as_posix())
        set_peft_model_state_dict(transformer, state, adapter_name=lora_spec.name)
    if len(profile.specs) > 1:
        transformer.set_adapters([lora_spec.name for lora_spec in profile.specs])
    return transformer.to(device=device, dtype=dtype).eval()


def _load_image(path: str, size: int):
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return image


def build_sgfr_dataset(data_path: str, max_dataset_size: int = -1):
    import datasets

    root = Path(data_path).expanduser()
    paths = [root] if root.is_file() else sorted(
        path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTS
    )
    if max_dataset_size > 0:
        paths = paths[:max_dataset_size]
    values = {"filename": [], "image_path": []}
    seen: dict[str, int] = {}
    for path in paths:
        count = seen.get(path.stem, 0)
        seen[path.stem] = count + 1
        values["filename"].append(path.stem if count == 0 else f"{path.stem}-{count}")
        values["image_path"].append(path.as_posix())
    return datasets.Dataset.from_dict(
        values,
        features=datasets.Features(
            {"filename": datasets.Value("string"), "image_path": datasets.Value("string")}
        ),
    )


class SgfrPlugin(DiffusionModelPlugin):
    names = ("flux2-klein-9b-distilled-sgfr",)
    family = "flux2"
    requires = ("peft", "safetensors")

    def build_device(self, cfg):
        return "cpu"

    @staticmethod
    def _klein_cache(cfg) -> str:
        return cfg.path or DEFAULT_KLEIN_CACHE_DIR.as_posix()

    def cache_identity(self, cfg) -> str:
        weights = SGFR_MODELS_DIR / "weights"
        payload = "\0".join(
            (
                str(Path(self._klein_cache(cfg)).expanduser().resolve()),
                str((weights / "exp4_v2_multibucket_lora_final.safetensors").resolve()),
                "base:128:128",
                str((weights / "distill_stage1_4to2_lora_final.safetensors").resolve()),
                "distill1:256:256",
                str((weights / "distill_stage2_2to1_lora_final.safetensors").resolve()),
                "distill2:256:256",
                "merged",
            )
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        sgfr = load_sgfr_module(klein_cache_dir=self._klein_cache(cfg))
        model = load_sgfr_transformer(sgfr, device=device, dtype=dtype)
        merge_and_unload_lora(model, sgfr)
        return self.finalize_pipeline(model, cfg, device=device, apply_patches=apply_patches)

    def collect_options_class(self):
        return SgfrCollectOptions

    def build_calib_dataset(self, cfg, options=None):
        return build_sgfr_dataset(cfg.data_path, max_dataset_size=cfg.num_samples)

    def collect_calib_samples(self, config, collect_config, dataset, options=None):
        from tqdm import tqdm

        from deepcompressor.app.diffusion.dataset.collect.utils import CollectHook

        options = options or SgfrCollectOptions()
        device = config.pipeline.device
        model_root = options.model_root or SGFR_MODELS_DIR.as_posix()
        klein_cache = options.klein_cache_dir or self._klein_cache(config.pipeline)
        sgfr = load_sgfr_module(
            model_root=model_root,
            klein_cache_dir=klein_cache,
            classifier=options.classifier,
            mask_fusion=options.mask_fusion,
        )
        runtime = sgfr.load_runtime(device=device, dtype=config.pipeline.dtype)
        model = runtime["transformer"]
        if options.merge_lora:
            merge_and_unload_lora(model, sgfr)
        self.finalize_pipeline(model, config.pipeline, device=device, apply_patches=True)

        samples_path = Path(config.output.root) / "samples"
        caches_path = Path(config.output.root) / "caches"
        samples_path.mkdir(parents=True, exist_ok=True)
        caches_path.mkdir(parents=True, exist_ok=True)
        caches: list[dict] = []
        model.register_forward_hook(CollectHook(caches=caches), with_kwargs=True)
        steps = collect_config.steps if collect_config.steps > 0 else config.eval.num_steps
        guidance = (
            collect_config.guidance_scale
            if collect_config.guidance_scale is not None
            else config.eval.guidance_scale
        )
        print(f"In total {len(dataset)} samples")
        print(f"Evaluating SGFR with batch size 1, steps={steps}")
        for batch in tqdm(dataset.iter(batch_size=1, drop_last_batch=False), desc="Data", leave=False):
            filename = batch["filename"][0]
            result = sgfr.run_inference(
                image=_load_image(batch["image_path"][0], sgfr.DSIZE),
                prompt=sgfr.DEFAULT_PROMPT,
                steps=steps,
                guidance_scale=guidance,
                seed=hash_str_to_int(filename),
                device=device,
            )
            num_guidances = len(caches) // steps
            if num_guidances <= 0 or len(caches) != steps * num_guidances:
                raise RuntimeError(f"Unexpected number of SGFR caches: {len(caches)}")
            result.save(samples_path / f"{filename}.png")
            for step in range(steps):
                for guidance_index in range(num_guidances):
                    cache = caches[step * num_guidances + guidance_index]
                    cache.update(filename=filename, step=step, guidance=guidance_index)
                    cache = tree_map(
                        lambda value: torch.from_numpy(value.float().numpy()).to(value.dtype), cache
                    )
                    torch.save(cache, caches_path / f"{filename}-{step:05d}-{guidance_index}.pt")
            caches.clear()
        return True

    def model_types(self):
        from diffusers import Flux2Transformer2DModel

        return (Flux2Transformer2DModel,)

    def block_types(self):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2SingleTransformerBlock,
            Flux2TransformerBlock,
        )

        return (Flux2TransformerBlock, Flux2SingleTransformerBlock)

    def attention_types(self):
        from .flux2_klein import Flux2KleinPlugin

        return Flux2KleinPlugin().attention_types()

    def feed_forward_types(self):
        from .flux2_klein import Flux2KleinPlugin

        return Flux2KleinPlugin().feed_forward_types()

    def activation_cache_layout(self, module):
        from .flux2_klein import Flux2KleinPlugin

        return Flux2KleinPlugin().activation_cache_layout(module)

    def block_replay_layout(self, module):
        from .flux2_klein import Flux2KleinPlugin

        return Flux2KleinPlugin().block_replay_layout(module)

    def struct_factory(self, kind):
        if kind == "model":
            from .flux2_klein import Flux2Struct

            return Flux2Struct._default_construct
        return None


model_plugin_registry.register(SgfrPlugin)
