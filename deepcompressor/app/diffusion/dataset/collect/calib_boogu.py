# -*- coding: utf-8 -*-
"""Collect transformer calibration data for Boogu-Image Edit Turbo."""

import inspect
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets
import torch
import yaml
from omniconfig import configclass
from PIL import Image, ImageOps
from torch import nn
from tqdm import tqdm

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.utils.common import hash_str_to_int, tree_map, tree_split


REPO_ROOT = Path(__file__).resolve().parents[5]
BOOGU_ROOT = REPO_ROOT / "Boogu-Image"
DEFAULT_ARGV = ["examples/diffusion/configs/collect/boogu-image-edit-turbo.yaml"]


def process(x: torch.Tensor) -> torch.Tensor:
    """Materialize a portable CPU tensor without changing its dtype."""
    dtype = x.dtype
    if x.is_complex():
        return torch.from_numpy(x.numpy()).to(dtype)
    return torch.from_numpy(x.float().numpy()).to(dtype)


class BooguCollectHook:
    """Capture Boogu transformer's positional input as DeepCompressor caches."""

    def __init__(self, caches: list[dict[str, Any]]) -> None:
        self.caches = caches

    def __call__(
        self,
        module: nn.Module,
        input_args: tuple[Any, ...],
        input_kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        signature = inspect.signature(module.forward)
        arguments = dict(signature.bind(*input_args, **input_kwargs).arguments)
        hidden_states = arguments.pop("hidden_states")
        cache = {
            "input_args": [hidden_states],
            "input_kwargs": arguments,
            "outputs": output,
        }
        cache = tree_map(lambda x: x.detach().cpu(), cache)
        self.caches.extend(tree_split(cache))


class BooguPadInstructionHook:
    """Pad instruction features and masks before the transformer sees them."""

    def __init__(self, sequence_length: int) -> None:
        self.sequence_length = sequence_length

    def __call__(
        self,
        module: nn.Module,
        input_args: tuple[Any, ...],
        input_kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        signature = inspect.signature(module.forward)
        arguments = signature.bind(*input_args, **input_kwargs)
        hidden_states = arguments.arguments["instruction_hidden_states"]
        attention_mask = arguments.arguments["instruction_attention_mask"]
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(f"Expected tensor instruction features, got {type(hidden_states)}")
        sequence_length = hidden_states.shape[1]
        if sequence_length > self.sequence_length:
            raise ValueError(
                f"Instruction length {sequence_length} exceeds configured padding length "
                f"{self.sequence_length}"
            )
        if attention_mask.shape[1] != sequence_length:
            raise ValueError(
                f"Instruction feature/mask length mismatch: {sequence_length} != {attention_mask.shape[1]}"
            )
        pad_length = self.sequence_length - sequence_length
        if pad_length:
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad_length))
            attention_mask = torch.nn.functional.pad(attention_mask, (0, pad_length), value=0)
            arguments.arguments["instruction_hidden_states"] = hidden_states
            arguments.arguments["instruction_attention_mask"] = attention_mask
        return arguments.args, arguments.kwargs


@configclass
@dataclass
class CollectConfig:
    """Configuration for Boogu-Image Edit Turbo calibration collection."""

    root: str = "datasets"
    dataset_name: str = "qdiff-edit"
    data_path: str = "examples/diffusion/prompts/qdiff_edit.yaml"
    images_path: str = "datasets/torch.bfloat16/flux2-klein-9b/fmeuler50-g4.0/qdiff/s128/samples"
    model_path: str = "Boogu/Boogu-Image-0.1-Edit-Turbo"
    boogu_root: str = BOOGU_ROOT.as_posix()
    num_samples: int = 128
    steps: int = 4
    device: str = "cuda:0"
    seed: int = 42
    instruction_sequence_length: int = 256
    max_input_image_pixels: int = 2048 * 2048
    max_input_image_side_length: int = 2048 * 2
    local_files_only: bool = True


def get_dataset(data_path: str, images_path: str, max_dataset_size: int = -1) -> datasets.Dataset:
    with open(data_path, encoding="utf-8") as file:
        instructions = yaml.safe_load(file)
    if not isinstance(instructions, dict):
        raise ValueError(f"Expected a prompt mapping in {data_path}")

    images_root = Path(images_path).expanduser()
    records = []
    for key, instruction in instructions.items():
        filename = str(key).zfill(4)
        image_path = images_root / f"{filename}.png"
        if image_path.is_file():
            records.append((filename, str(instruction), image_path.as_posix()))

    if max_dataset_size > 0 and len(records) > max_dataset_size:
        random.Random(0).shuffle(records)
        records = sorted(records[:max_dataset_size])
    if not records:
        raise ValueError(f"No matching PNG files found for {data_path} under {images_path}")

    return datasets.Dataset.from_dict(
        {
            "filename": [record[0] for record in records],
            "instruction": [record[1] for record in records],
            "image_path": [record[2] for record in records],
        },
        features=datasets.Features(
            {
                "filename": datasets.Value("string"),
                "instruction": datasets.Value("string"),
                "image_path": datasets.Value("string"),
            }
        ),
    )


def _build_pipeline(config: DiffusionPtqRunConfig, collect_config: CollectConfig):
    boogu_root = Path(collect_config.boogu_root).expanduser().resolve()
    if not boogu_root.is_dir():
        raise FileNotFoundError(f"Boogu-Image root not found: {boogu_root}")
    if boogu_root.as_posix() not in sys.path:
        sys.path.insert(0, boogu_root.as_posix())

    from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

    pipeline = BooguImageTurboPipeline.from_pretrained(
        collect_config.model_path,
        torch_dtype=config.pipeline.dtype,
        trust_remote_code=True,
        local_files_only=collect_config.local_files_only,
    )
    return pipeline.to(collect_config.device)


def collect(config: DiffusionPtqRunConfig, collect_config: CollectConfig, dataset: datasets.Dataset) -> None:
    samples_dirpath = Path(config.output.root) / "samples"
    caches_dirpath = Path(config.output.root) / "caches"
    samples_dirpath.mkdir(parents=True, exist_ok=True)
    caches_dirpath.mkdir(parents=True, exist_ok=True)

    pipeline = _build_pipeline(config, collect_config)
    model = pipeline.transformer
    assert isinstance(model, nn.Module)
    caches: list[dict[str, Any]] = []
    pad_hook = model.register_forward_pre_hook(
        BooguPadInstructionHook(collect_config.instruction_sequence_length), with_kwargs=True
    )
    hook = model.register_forward_hook(BooguCollectHook(caches), with_kwargs=True)

    print(f"In total {len(dataset)} samples")
    print(f"Evaluating Boogu edit pipeline with batch size 1, steps={collect_config.steps}")
    print(f"Padding instruction features to {collect_config.instruction_sequence_length} tokens")
    pipeline.set_progress_bar_config(desc="Sampling", leave=False, dynamic_ncols=True, position=1)
    try:
        for sample in tqdm(dataset, desc="Data", leave=False, dynamic_ncols=True):
            filename = sample["filename"]
            image_path = sample["image_path"]
            input_image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
            input_image_paths = [[image_path]]
            input_images = [[input_image]]
            generator = torch.Generator(device=collect_config.device).manual_seed(
                collect_config.seed if collect_config.seed >= 0 else hash_str_to_int(filename)
            )

            result = pipeline(
                instruction=[sample["instruction"]],
                input_image_paths=input_image_paths,
                input_images=input_images,
                negative_instruction="",
                height=None,
                width=None,
                align_res=True,
                max_input_image_pixels=collect_config.max_input_image_pixels,
                max_input_image_side_length=collect_config.max_input_image_side_length,
                num_inference_steps=collect_config.steps,
                text_guidance_scale=1.0,
                image_guidance_scale=1.0,
                empty_instruction_guidance_scale=0.0,
                use_dmd_student_inference=True,
                dmd_conditioning_sigma=0.0,
                generator=generator,
            )

            if len(caches) != collect_config.steps:
                raise RuntimeError(
                    f"Unexpected number of caches for {filename}: "
                    f"{len(caches)} != {collect_config.steps}"
                )
            result.images[0].save(samples_dirpath / f"{filename}.png")
            for step, cache in enumerate(caches):
                cache["filename"] = filename
                cache["step"] = step
                cache["guidance"] = 0
                cache = tree_map(lambda x: process(x), cache)
                torch.save(cache, caches_dirpath / f"{filename}-{step:05d}-0.pt")
            caches.clear()
    finally:
        hook.remove()
        pad_hook.remove()


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(CollectConfig, scope="collect", prefix="collect")
    argv = sys.argv[1:] or DEFAULT_ARGV
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(argv)
    ptq_config, collect_config = configs[""], configs["collect"]
    assert isinstance(ptq_config, DiffusionPtqRunConfig)
    assert isinstance(collect_config, CollectConfig)
    if unused_cfgs:
        print(f"Warning: unused configurations {unused_cfgs}")
    if unused_args is not None:
        print(f"Warning: unused arguments {unused_args}")
    assert not unknown_args, f"Unknown arguments: {unknown_args}"

    ptq_config.eval.num_steps = collect_config.steps
    ptq_config.eval.guidance_scale = 1.0
    ptq_config.eval.protocol = f"dmd{collect_config.steps}-g1.0"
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
        collect_config.images_path,
        max_dataset_size=collect_config.num_samples,
    )
    print(f"Matched {len(dataset)} prompt/image pairs")
    ptq_config.output.root = collect_dirpath
    os.makedirs(ptq_config.output.root, exist_ok=True)
    collect(ptq_config, collect_config, dataset)
