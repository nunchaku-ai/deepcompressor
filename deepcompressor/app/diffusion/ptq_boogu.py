# -*- coding: utf-8 -*-
"""PTQ entry point for the Boogu-Image Edit Turbo transformer."""

import gc
import os
import pprint
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from omniconfig import configclass
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOOGU_ROOT = REPO_ROOT / "Boogu-Image"
if DEFAULT_BOOGU_ROOT.is_dir() and DEFAULT_BOOGU_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, DEFAULT_BOOGU_ROOT.as_posix())

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.nn.patch import (
    replace_boogu_attention_with_fused_qkv,
    replace_boogu_feed_forward_with_fused_linear,
    remove_boogu_unfused_qkv,
    shift_boogu_silu_linear_inputs,
)
from deepcompressor.app.diffusion.nn.struct import BooguStruct, DiffusionModelStruct
from deepcompressor.app.diffusion.ptq import ptq
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import get_distributed_runtime


__all__ = ["main"]
DEFAULT_ARGV = [
    "examples/diffusion/configs/svdquant/__default__.yaml",
    "examples/diffusion/configs/svdquant/nvfp4.yaml",
    "examples/diffusion/configs/svdquant/gptq.yaml",
    "examples/diffusion/configs/model/boogu-image-edit-turbo.yaml",
]


@configclass
@dataclass
class BooguPtqConfig:
    """Boogu model location and transformer-only PTQ runtime options."""

    model_path: str = "Boogu/Boogu-Image-0.1-Edit-Turbo"
    boogu_root: str = DEFAULT_BOOGU_ROOT.as_posix()
    device: str = "cuda:0"
    local_files_only: bool = True


def _ensure_boogu_import(boogu_root: str) -> None:
    root = Path(boogu_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Boogu-Image root not found: {root}")
    if root.as_posix() not in sys.path:
        sys.path.insert(0, root.as_posix())


def _load_transformer(
    config: DiffusionPtqRunConfig,
    boogu_config: BooguPtqConfig,
    device: torch.device | str | None = None,
):
    _ensure_boogu_import(boogu_config.boogu_root)
    from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel

    model = BooguImageTransformer2DModel.from_pretrained(
        boogu_config.model_path,
        subfolder="transformer",
        torch_dtype=config.pipeline.dtype,
        local_files_only=boogu_config.local_files_only,
    )
    model.requires_grad_(False)
    model.eval()
    return model.to(device or boogu_config.device)


def _resolve_save_options(config: DiffusionPtqRunConfig) -> tuple[str, bool]:
    save_dirpath = os.path.join(config.output.running_job_dirpath, "cache")
    if not config.save_model or config.save_model.lower() in ("false", "none", "null", "nil"):
        return save_dirpath, False
    if config.save_model.lower() in ("true", "default"):
        return os.path.join(config.output.running_job_dirpath, "model"), True
    return os.path.abspath(os.path.expanduser(config.save_model)), True


def main(
    config: DiffusionPtqRunConfig,
    boogu_config: BooguPtqConfig,
    logging_level: int = tools.logging.DEBUG,
) -> SimpleNamespace:
    """Quantize the Boogu denoising transformer without loading MLLM or VAE."""
    dist = get_distributed_runtime(initialize=True)
    if dist.is_distributed:
        config.output.timestamp = dist.broadcast_object(config.output.timestamp if dist.is_main_process else None)
    if dist.is_main_process:
        config.output.lock()
    config_path = config.output.get_running_job_path("config.yaml")
    log_path = config.output.get_running_job_path("run.log")
    if dist.is_distributed and not dist.is_main_process:
        rank_dirpath = os.path.join(config.output.running_job_dirpath, f"rank-{dist.rank}")
        os.makedirs(rank_dirpath, exist_ok=True)
        config_path = os.path.join(rank_dirpath, "config.yaml")
        log_path = os.path.join(rank_dirpath, "run.log")
    config.dump(path=config_path)
    tools.logging.setup(path=log_path, level=logging_level)
    logger = tools.logging.getLogger(__name__)

    logger.info("=== Configurations ===")
    tools.logging.info(config.formatted_str(), logger=logger)
    logger.info("=== Boogu Configurations ===")
    tools.logging.info(pprint.pformat(boogu_config, indent=2, width=120), logger=logger)
    logger.info("=== Output Directory ===")
    logger.info(config.output.job_dirpath)
    if dist.is_distributed:
        logger.info(
            "=== Distributed PTQ === rank=%d local_rank=%d world_size=%d device=%s",
            dist.rank,
            dist.local_rank,
            dist.world_size,
            dist.device,
        )

    logger.info("=== Start Quantizing Boogu Transformer ===")
    tools.logging.Formatter.indent_inc()
    model = _load_transformer(config, boogu_config, device=dist.device)
    replace_boogu_attention_with_fused_qkv(model)
    replace_boogu_feed_forward_with_fused_linear(model)
    shift_boogu_silu_linear_inputs(model)
    model_struct = DiffusionModelStruct.construct(model)
    if not isinstance(model_struct, BooguStruct):
        raise TypeError(f"Expected BooguStruct, got {type(model_struct).__name__}")
    remove_boogu_unfused_qkv(model)
    logger.info(
        "* Loaded %d blocks, %d attentions",
        model_struct.num_blocks,
        sum(1 for _ in model_struct.iter_attention_structs()),
    )
    tools.logging.Formatter.indent_dec()

    save_dirpath, save_model = _resolve_save_options(config)
    model_struct = ptq(
        model_struct,
        config.quant,
        cache=config.cache,
        load_dirpath=config.load_from,
        save_dirpath=save_dirpath if dist.is_main_process else "",
        copy_on_save=config.copy_on_save,
        save_model=save_model and dist.is_main_process,
        cache_read_only=not dist.is_main_process,
    )
    dist.barrier()
    if dist.is_main_process and config.skip_eval and not config.skip_gen:
        logger.info("=== Running Quantized Boogu Inference Test ===")
        from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

        pipeline = BooguImageTurboPipeline.from_pretrained(
            boogu_config.model_path,
            transformer=None,
            torch_dtype=config.pipeline.dtype,
            trust_remote_code=True,
            local_files_only=boogu_config.local_files_only,
        )
        pipeline.set_transformer(model_struct.module)
        pipeline.to(boogu_config.device)
        source_path = REPO_ROOT / (
            "datasets/torch.bfloat16/flux2-klein-9b/fmeuler50-g4.0/"
            "qdiff/s128/samples/0284.png"
        )
        instruction = (
            "Keep the young boy who is holding a kite in his hands. "
            "Change the kite's colour from blue and yellow to red and orange."
        )
        image = pipeline(
            instruction=[instruction],
            input_image_paths=[[source_path.as_posix()]],
            input_images=[[Image.open(source_path).convert("RGB")]],
            negative_instruction="",
            height=None,
            width=None,
            align_res=True,
            max_input_image_pixels=2048 * 2048,
            max_input_image_side_length=2048 * 2,
            num_inference_steps=4,
            text_guidance_scale=1.0,
            image_guidance_scale=1.0,
            empty_instruction_guidance_scale=0.0,
            use_dmd_student_inference=True,
            dmd_conditioning_sigma=0.0,
            generator=torch.Generator(boogu_config.device).manual_seed(42),
        ).images[0]
        output_path = config.output.get_running_job_path("boogu-quantized-test-0284.png")
        image.save(output_path)
        logger.info("* Saved quantized inference result to %s", output_path)
    logger.info("=== Boogu Transformer PTQ Complete ===")
    if dist.is_main_process:
        config.output.unlock()
    return SimpleNamespace(transformer=model_struct.module)


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(BooguPtqConfig, scope="boogu", prefix="boogu")
    argv = sys.argv[1:] or DEFAULT_ARGV
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(argv)
    config, boogu_config = configs[""], configs["boogu"]
    assert isinstance(config, DiffusionPtqRunConfig)
    assert isinstance(boogu_config, BooguPtqConfig)
    if unused_cfgs:
        tools.logging.warning(f"Unused configurations: {unused_cfgs}")
    if unused_args is not None:
        tools.logging.warning(f"Unused arguments: {unused_args}")
    assert not unknown_args, f"Unknown arguments: {unknown_args}"
    try:
        main(config, boogu_config, logging_level=tools.logging.DEBUG)
    except Exception as error:
        dist = get_distributed_runtime(initialize=False)
        tools.logging.Formatter.indent_reset()
        tools.logging.error("=== Error ===")
        tools.logging.error(traceback.format_exc())
        tools.logging.shutdown()
        traceback.print_exc()
        if dist.is_main_process:
            config.output.unlock(error=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise error
