# -*- coding: utf-8 -*-
"""Collect calibration dataset."""

import os
from dataclasses import dataclass

import datasets
import torch
from omniconfig import configclass
from torch import nn
from tqdm import tqdm

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.utils.common import hash_str_to_int, tree_map

from deepcompressor.app.diffusion.utils import get_control
from deepcompressor.app.diffusion.dataset.data import get_dataset
from deepcompressor.app.diffusion.dataset.collect.utils import CollectHook


def process(x: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    return torch.from_numpy(x.float().numpy()).to(dtype)


def collect(config: DiffusionPtqRunConfig, dataset: datasets.Dataset, collect_config=None, options=None):
    plugin = model_plugin_registry.maybe_get(config.pipeline.name)
    if plugin is not None and plugin.collect_calib_samples(config, collect_config, dataset, options):
        return

    samples_dirpath = os.path.join(config.output.root, "samples")
    caches_dirpath = os.path.join(config.output.root, "caches")
    os.makedirs(samples_dirpath, exist_ok=True)
    os.makedirs(caches_dirpath, exist_ok=True)
    caches = []

    pipeline = config.pipeline.build()
    model = plugin.extract_model(pipeline) if plugin is not None else (
        pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer
    )
    assert isinstance(model, nn.Module)
    model.register_forward_hook(CollectHook(caches=caches), with_kwargs=True)

    batch_size = config.eval.batch_size
    print(f"In total {len(dataset)} samples")
    print(f"Evaluating with batch size {batch_size}")
    pipeline.set_progress_bar_config(desc="Sampling", leave=False, dynamic_ncols=True, position=1)
    for batch in tqdm(
        dataset.iter(batch_size=batch_size, drop_last_batch=False),
        desc="Data",
        leave=False,
        dynamic_ncols=True,
        total=(len(dataset) + batch_size - 1) // batch_size,
    ):
        filenames = batch["filename"]
        prompts = batch["prompt"]
        
        seeds = [hash_str_to_int(name) for name in filenames]
        generators = [torch.Generator(device=pipeline.device).manual_seed(seed) for seed in seeds]
        pipeline_kwargs = config.eval.get_pipeline_kwargs()

        task = config.pipeline.task
        control_root = config.eval.control_root
        if task in ["canny-to-image", "depth-to-image", "inpainting"]:
            dataset_name = collect_config.dataset_name if collect_config is not None else dataset.config_name
            controls = get_control(
                task,
                batch["image"],
                names=batch["filename"],
                data_root=os.path.join(
                    control_root,
                    dataset_name,
                    f"{dataset.config_name}-{config.eval.num_samples}",
                ),
            )
            if task == "inpainting":
                pipeline_kwargs["image"] = controls[0]
                pipeline_kwargs["mask_image"] = controls[1]
            else:
                pipeline_kwargs["control_image"] = controls

        call_kwargs = {"prompt": prompts, "generator": generators, **pipeline_kwargs}
        if plugin is not None:
            call_kwargs = plugin.prepare_calib_inputs(pipeline, call_kwargs)
        result = pipeline(**call_kwargs)
        if hasattr(result, "images"):
            result_images = result.images
        else:
            # A video pipeline returns clips, one per prompt -- as `.frames` on a pipeline that
            # wraps its output, or bare when the caller asked for one named output. Keep the
            # first frame of each as the inspection sample so the bookkeeping below stays one
            # entry per prompt.
            clips = result.frames if hasattr(result, "frames") else result
            result_images = [_first_frame_as_image(clip) for clip in clips]
        # How many forwards a step costs is the scheduler's business -- one, or two where the
        # guidance is run as a second pass -- and how many steps happen at all is the sampler's:
        # H3 asked for eight and made seven. So the split is derived from what was actually
        # captured, and the requested count only says which of the two factors to divide out.
        num_guidances = max(1, (len(caches) // batch_size) // max(1, config.eval.num_steps))
        num_steps = len(caches) // (batch_size * num_guidances)
        assert len(caches) == batch_size * num_steps * num_guidances, (
            f"Unexpected number of caches: {len(caches)} != {batch_size} (batch) * {num_steps} "
            f"(steps) * {num_guidances} (guidances)"
        )
        for j, (filename, image) in enumerate(zip(filenames, result_images, strict=True)):
            # A pipeline asked for latents returns no picture; the caches are the point, and the
            # sample image is only there to look at.
            if image is not None:
                image.save(os.path.join(samples_dirpath, f"{filename}.png"))
            for s in range(num_steps):
                for g in range(num_guidances):
                    c = caches[s * batch_size * num_guidances + g * batch_size + j]
                    c["filename"] = filename
                    c["step"] = s
                    c["guidance"] = g
                    c = tree_map(lambda x: process(x), c)
                    torch.save(c, os.path.join(caches_dirpath, f"{filename}-{s:05d}-{g}.pt"))
        caches.clear()


def _first_frame_as_image(clip):
    """The first frame of a generated clip as a PIL image, or `None` when there is no picture.

    A pipeline run without its decode stage returns latents, which are not frames of anything;
    the caches are what calibration is after and the sample image only exists to be looked at.
    """
    import numpy as np
    from PIL import Image

    frame = clip[0] if len(clip) else None
    if frame is None:
        return None
    if isinstance(frame, Image.Image):
        return frame
    if torch.is_tensor(frame):
        frame = frame.detach().to("cpu")
    frame = np.asarray(frame)
    # Pixels are (height, width, channels); anything else came out of the denoiser, not a decoder.
    if frame.ndim != 3 or frame.shape[-1] not in (1, 3, 4):
        return None
    if frame.dtype != np.uint8:
        frame = (np.clip(frame, 0.0, 1.0) * 255).round().astype(np.uint8)
    return Image.fromarray(frame)


@configclass
@dataclass
class CollectConfig:
    """What every model's calibration collection is told, whoever draws the samples.

    A model that draws its own samples usually needs more than this. Those options are
    declared by its plugin and parsed under their own scope, so that asking for one model's
    checkout directory does not put it on every other model's command line.

    Args:
        root (`str`, *optional*, defaults to `"datasets"`):
            Root directory to save the collected dataset.
        dataset_name (`str`, *optional*, defaults to `"qdiff"`):
            Name of the collected dataset.
        data_path (`str`, *optional*, defaults to `"prompts/qdiff.yaml"`):
            Path to the prompt file.
        num_samples (`int`, *optional*, defaults to `128`):
            Number of samples to collect.
        steps (`int`, *optional*, defaults to `-1`):
            Denoising steps per sample, or -1 to keep the number the protocol asks for.
        guidance_scale (`float`, *optional*):
            Guidance scale, or unset to keep the scale the protocol asks for.
    """

    root: str = "datasets"
    dataset_name: str = "qdiff"
    data_path: str = "prompts/qdiff.yaml"
    num_samples: int = 128
    steps: int = -1
    guidance_scale: float | None = None


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(CollectConfig, scope="collect", prefix="collect")
    for options_scope, options_class in model_plugin_registry.collect_options_classes():
        parser.add_config(
            options_class, scope=f"collect_{options_scope}", prefix=f"collect_{options_scope}"
        )
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args()
    ptq_config, collect_config = configs[""], configs["collect"]
    assert isinstance(ptq_config, DiffusionPtqRunConfig)
    assert isinstance(collect_config, CollectConfig)
    if len(unused_cfgs) > 0:
        print(f"Warning: unused configurations {unused_cfgs}")
    if unused_args is not None:
        print(f"Warning: unused arguments {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"

    ptq_config.eval.update_sampling(
        num_steps=collect_config.steps if collect_config.steps > 0 else None,
        guidance_scale=collect_config.guidance_scale,
    )
    collect_dirpath = os.path.join(
        collect_config.root,
        str(ptq_config.pipeline.dtype),
        ptq_config.pipeline.name,
        ptq_config.eval.protocol,
        collect_config.dataset_name,
        f"s{collect_config.num_samples}",
    )
    print(f"Saving caches to {collect_dirpath}")

    plugin = model_plugin_registry.maybe_get(ptq_config.pipeline.name)
    options = configs.get(f"collect_{plugin.collect_scope}") if plugin is not None else None
    dataset = plugin.build_calib_dataset(collect_config, options) if plugin is not None else None
    if dataset is None:
        dataset = get_dataset(
            collect_config.data_path,
            max_dataset_size=collect_config.num_samples,
            return_gt=ptq_config.pipeline.task in ["canny-to-image"],
            repeat=1,
        )

    ptq_config.output.root = collect_dirpath
    os.makedirs(ptq_config.output.root, exist_ok=True)
    collect(ptq_config, dataset=dataset, collect_config=collect_config, options=options)
