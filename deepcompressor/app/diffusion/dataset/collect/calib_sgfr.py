# -*- coding: utf-8 -*-
"""Collect calibration dataset for StrongGlassReflectionRemoval."""

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import datasets
import torch
from omniconfig import configclass
from PIL import Image, ImageOps
from torch import nn
from tqdm import tqdm

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.dataset.collect.utils import CollectHook
from deepcompressor.app.diffusion.nn.patch import (
    replace_fused_linear_with_concat_linear,
    replace_up_block_conv_with_concat_conv,
    shift_input_activations,
)
from deepcompressor.utils.common import hash_str_to_int, tree_map


REPO_ROOT = Path(__file__).resolve().parents[5]
SGFR_PIPELINE_PATH = REPO_ROOT / "strongglassreflectionremoval" / "src" / "glass_removal_pipeline.py"
SGFR_PROJECT_ROOT = SGFR_PIPELINE_PATH.parent.parent
SGFR_MODELS_DIR = SGFR_PROJECT_ROOT / "models"
KLEIN_CACHE_NAME = "models--black-forest-labs--FLUX.2-klein-9B"
SGFR_KLEIN_CACHE_DIR = SGFR_MODELS_DIR / KLEIN_CACHE_NAME
DEFAULT_KLEIN_CACHE_DIR = Path("/root/models--black-forest-labs--FLUX.2-klein-9B")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_ARGV = [
    "examples/diffusion/configs/model/flux2-klein-9b-distilled.yaml",
    "examples/diffusion/configs/collect/sgfr.yaml",
]
DEFAULT_LOG_PATH = "logs/calib_sgfr_512_deepcompressor2.log"


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _setup_default_logging(enabled: bool) -> object | None:
    if not enabled:
        return None
    log_path = Path(DEFAULT_LOG_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)
    print(f"Logging to {log_path}", flush=True)
    return log_file


def process(x: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    return torch.from_numpy(x.float().numpy()).to(dtype)


def _bool_env(value: bool) -> str:
    return "1" if value else "0"


def _prepare_sgfr_import(klein_cache_dir: Path) -> None:
    """Make SGFR's import-time Klein snapshot resolver see the external model root."""
    if not klein_cache_dir.is_dir():
        raise FileNotFoundError(f"Klein cache dir not found: {klein_cache_dir}")

    SGFR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if SGFR_KLEIN_CACHE_DIR.exists() or SGFR_KLEIN_CACHE_DIR.is_symlink():
        if SGFR_KLEIN_CACHE_DIR.resolve() == klein_cache_dir.resolve():
            return
        raise FileExistsError(
            f"{SGFR_KLEIN_CACHE_DIR} already exists and does not point to {klein_cache_dir}. "
            "Remove it or set collect.klein_cache_dir to the matching Klein cache dir."
        )
    SGFR_KLEIN_CACHE_DIR.symlink_to(klein_cache_dir, target_is_directory=True)


def _load_sgfr_module(model_root: str, klein_cache_dir: str, *, classifier: bool, mask_fusion: bool):
    model_root_path = Path(model_root).expanduser().resolve()
    klein_cache_path = Path(klein_cache_dir).expanduser().resolve()
    _prepare_sgfr_import(klein_cache_path)

    os.environ["CLASSIFIER"] = _bool_env(classifier)
    os.environ["MASK_FUSION"] = _bool_env(mask_fusion)

    module_name = "sgfr_glass_removal_pipeline_for_calib"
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


def _load_image(path: str, size: int) -> Image.Image:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return image


def _merge_and_unload_lora(model: nn.Module, sgfr) -> None:
    adapter_names = [spec.name for spec in sgfr.LORA_PROFILES["distill_1step"].specs]
    print(f"[LoRA] fusing adapters into transformer: {adapter_names}", flush=True)
    model.fuse_lora(adapter_names=adapter_names)
    model.unload_lora()
    print("[LoRA] fused and unloaded adapters", flush=True)


def collect(config: DiffusionPtqRunConfig, collect_config: "CollectConfig", dataset: datasets.Dataset):
    samples_dirpath = os.path.join(config.output.root, "samples")
    caches_dirpath = os.path.join(config.output.root, "caches")
    os.makedirs(samples_dirpath, exist_ok=True)
    os.makedirs(caches_dirpath, exist_ok=True)
    caches = []

    sgfr = _load_sgfr_module(
        collect_config.model_root,
        collect_config.klein_cache_dir,
        classifier=collect_config.classifier,
        mask_fusion=collect_config.mask_fusion,
    )
    runtime = sgfr.load_runtime(device=collect_config.device, dtype=config.pipeline.dtype)
    model = runtime["transformer"]
    if collect_config.merge_lora:
        _merge_and_unload_lora(model, sgfr)
    replace_fused_linear_with_concat_linear(model)
    replace_up_block_conv_with_concat_conv(model)
    if config.pipeline.shift_activations:
        shift_input_activations(model)

    assert isinstance(model, nn.Module)
    model.register_forward_hook(CollectHook(caches=caches), with_kwargs=True)

    batch_size = 1
    print(f"In total {len(dataset)} samples")
    print(f"Evaluating SGFR with batch size {batch_size}, steps={collect_config.steps}")
    for batch in tqdm(
        dataset.iter(batch_size=batch_size, drop_last_batch=False),
        desc="Data",
        leave=False,
        dynamic_ncols=True,
        total=len(dataset),
    ):
        image_path = batch["image_path"][0]
        filename = batch["filename"][0]
        image = _load_image(image_path, sgfr.DSIZE)
        seed = hash_str_to_int(filename)

        result_image = sgfr.run_inference(
            image=image,
            prompt=sgfr.DEFAULT_PROMPT,
            steps=collect_config.steps,
            guidance_scale=collect_config.guidance_scale,
            seed=seed,
            device=collect_config.device,
        )

        num_guidances = (len(caches) // batch_size) // collect_config.steps
        num_steps = len(caches) // (batch_size * num_guidances)
        assert (
            len(caches) == batch_size * num_steps * num_guidances
        ), f"Unexpected number of caches: {len(caches)} != {batch_size} * {collect_config.steps} * {num_guidances}"

        result_image.save(os.path.join(samples_dirpath, f"{filename}.png"))
        for s in range(num_steps):
            for g in range(num_guidances):
                c = caches[s * batch_size * num_guidances + g * batch_size]
                c["filename"] = filename
                c["step"] = s
                c["guidance"] = g
                c = tree_map(lambda x: process(x), c)
                torch.save(c, os.path.join(caches_dirpath, f"{filename}-{s:05d}-{g}.pt"))
        caches.clear()


@configclass
@dataclass
class CollectConfig:
    """Configuration for collecting StrongGlassReflectionRemoval calibration data."""

    root: str = "datasets"
    dataset_name: str = "sgfr"
    data_path: str = "/root/group-aigc-data/zyj/data/src"
    model_root: str = SGFR_MODELS_DIR.as_posix()
    klein_cache_dir: str = DEFAULT_KLEIN_CACHE_DIR.as_posix()
    num_samples: int = 512
    steps: int = 1
    guidance_scale: float = 1.0
    device: str = "cuda:0"
    merge_lora: bool = True
    classifier: bool = False
    mask_fusion: bool = False


def get_dataset(data_path: str, max_dataset_size: int = -1) -> datasets.Dataset:
    root = Path(data_path).expanduser()
    if root.is_file():
        paths = [root]
    else:
        paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTS)
    if max_dataset_size > 0:
        paths = paths[:max_dataset_size]

    ret = {"filename": [], "image_path": []}
    seen: dict[str, int] = {}
    for path in paths:
        stem = path.stem
        count = seen.get(stem, 0)
        seen[stem] = count + 1
        filename = stem if count == 0 else f"{stem}-{count}"
        ret["filename"].append(filename)
        ret["image_path"].append(path.as_posix())

    return datasets.Dataset.from_dict(
        ret,
        features=datasets.Features(
            {
                "filename": datasets.Value("string"),
                "image_path": datasets.Value("string"),
            }
        ),
    )


if __name__ == "__main__":
    using_default_argv = len(sys.argv) == 1
    log_file = _setup_default_logging(using_default_argv)
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(CollectConfig, scope="collect", prefix="collect")
    argv = sys.argv[1:] or DEFAULT_ARGV
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(argv)
    ptq_config, collect_config = configs[""], configs["collect"]
    assert isinstance(ptq_config, DiffusionPtqRunConfig)
    assert isinstance(collect_config, CollectConfig)
    if len(unused_cfgs) > 0:
        print(f"Warning: unused configurations {unused_cfgs}")
    if unused_args is not None:
        print(f"Warning: unused arguments {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"

    ptq_config.eval.num_steps = collect_config.steps
    ptq_config.eval.guidance_scale = collect_config.guidance_scale
    ptq_config.eval.protocol = f"fmeuler{collect_config.steps}-g{collect_config.guidance_scale}"

    collect_dirpath = os.path.join(
        collect_config.root,
        str(ptq_config.pipeline.dtype),
        ptq_config.pipeline.name,
        ptq_config.eval.protocol,
        collect_config.dataset_name,
        f"s{collect_config.num_samples}",
    )
    print(f"Saving caches to {collect_dirpath}")

    dataset = get_dataset(
        collect_config.data_path,
        max_dataset_size=collect_config.num_samples,
    )

    ptq_config.output.root = collect_dirpath
    os.makedirs(ptq_config.output.root, exist_ok=True)
    collect(ptq_config, collect_config=collect_config, dataset=dataset)
    if log_file is not None:
        log_file.close()
