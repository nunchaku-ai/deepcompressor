# -*- coding: utf-8 -*-
"""PTQ quantization script for Flux2 Klein model.

Usage:
    python -m deepcompressor.app.diffusion.ptq_klein
"""

import gc
import json
import os
import pprint
import sys
import traceback

import torch
from diffusers import DiffusionPipeline

from deepcompressor.utils import tools

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.ptq import ptq
from deepcompressor.utils.distributed import get_distributed_runtime

__all__ = ["main"]


def main(config: DiffusionPtqRunConfig, logging_level: int = tools.logging.DEBUG) -> DiffusionPipeline:
    """Post-training quantization of a Flux2 Klein diffusion model.

    Args:
        config: The diffusion model post-training quantization configuration.
        logging_level: The logging level.

    Returns:
        The diffusion pipeline with quantized model.
    """
    low_rank = config.quant.wgts.low_rank
    dist = get_distributed_runtime(initialize=bool(low_rank and low_rank.task_parallel))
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
    logger.info("=== Dumped Configurations ===")
    tools.logging.info(pprint.pformat(config.dump(), indent=2, width=120), logger=logger)
    logger.info("=== Output Directory ===")
    logger.info(config.output.job_dirpath)

    logger.info("=== Start Evaluating ===")
    target_device = dist.device if dist.is_distributed else torch.device(config.pipeline.device)
    defer_full_pipeline_to_device = config.pipeline.name.startswith("flux2-klein")
    build_device = "cpu" if defer_full_pipeline_to_device else config.pipeline.device
    logger.info(
        f"* Building Flux2 Klein diffusion model pipeline"
        f"{' on cpu (text encoder stays off GPU during PTQ)' if defer_full_pipeline_to_device else ''}"
    )
    tools.logging.Formatter.indent_inc()
    pipeline = config.pipeline.build(device=build_device)

    if defer_full_pipeline_to_device:
        model_attr = "unet" if hasattr(pipeline, "unet") else "transformer"
        logger.info(f"* Moving pipeline {model_attr} to {target_device} for PTQ")
        setattr(pipeline, model_attr, getattr(pipeline, model_attr).to(target_device))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_dirpath = os.path.join(config.output.running_job_dirpath, "cache")
    save_model = False

    if "nf4" not in config.pipeline.name and "gguf" not in config.pipeline.name:
        model = DiffusionModelStruct.construct(pipeline)
        logger.info(f"Model config: {model.config}")
        tools.logging.Formatter.indent_dec()

        if config.save_model:
            if config.save_model.lower() in ("false", "none", "null", "nil"):
                save_model = False
            elif config.save_model.lower() in ("true", "default"):
                save_dirpath = os.path.join(config.output.running_job_dirpath, "model")
                save_model = True
            else:
                save_dirpath = config.save_model
                save_model = True

        model = ptq(
            model,
            config.quant,
            cache=config.cache,
            load_dirpath=config.load_from,
            save_dirpath=save_dirpath if dist.is_main_process else "",
            copy_on_save=config.copy_on_save,
            save_model=save_model and dist.is_main_process,
            cache_read_only=not dist.is_main_process,
        )

    dist.barrier()

    if config.pipeline.lora is not None:
        load_from = ""
        if config.quant.enabled_smooth:
            if config.load_from and os.path.exists(os.path.join(config.load_from, "smooth.pt")):
                load_from = os.path.join(config.load_from, "smooth.pt")
            elif config.cache.path and os.path.exists(config.cache.path.smooth):
                load_from = config.cache.path.smooth
            elif os.path.exists(os.path.join(save_dirpath, "smooth.pt")):
                load_from = os.path.join(save_dirpath, "smooth.pt")
            logger.info(f"* Loading smooth scales from {load_from}")
        config.pipeline.load_lora(pipeline, smooth_cache=torch.load(load_from) if load_from else None)

    if config.text is not None and config.text.is_enabled():
        from deepcompressor.app.llm.nn.patch import patch_attention, patch_gemma_rms_norm
        from deepcompressor.app.llm.ptq import ptq as llm_ptq

        for encoder_name, encoder, tokenizer in config.pipeline.extract_text_encoders(pipeline):
            if defer_full_pipeline_to_device and next(encoder.parameters(), None) is not None:
                logger.info(f"* Moving the text encoder {encoder_name} to {target_device} for PTQ")
                encoder = encoder.to(target_device)
                setattr(pipeline, encoder_name, encoder)
            logger.info(f"* Post-training quantizing the text encoder {encoder_name}")
            patch_attention(encoder)
            patch_gemma_rms_norm(encoder)
            encoder_save_dirpath = os.path.join(save_dirpath, "encoder")
            setattr(
                pipeline,
                encoder_name,
                llm_ptq(
                    encoder,
                    tokenizer,
                    config.text,
                    cache=config.text_cache,
                    load_dirpath=os.path.join(config.load_from, "encoder") if config.load_from else "",
                    save_dirpath=encoder_save_dirpath,
                    copy_on_save=config.copy_on_save,
                    save_model=save_model,
                ),
            )

    config.eval.gen_root = config.eval.gen_root.format(
        output=config.output.running_dirpath, job=config.output.running_job_dirname
    )

    if defer_full_pipeline_to_device and (config.pipeline.lora is not None or config.text is not None or not config.skip_gen):
        logger.info(f"* Moving the full pipeline to {target_device} for prompt-based generation")
        pipeline = pipeline.to(target_device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if config.skip_eval:
        if dist.is_main_process and not config.skip_gen:
            logger.info("* Running quantized Klein inference test")
            with torch.no_grad():
                pipeline.transformer = model
                image = pipeline(
                    prompt="A cat holding a sign that says hello world",
                    height=1024,
                    width=1024,
                    guidance_scale=config.eval.guidance_scale if hasattr(config.eval, "guidance_scale") else 4.0,
                    num_inference_steps=config.eval.num_steps if hasattr(config.eval, "num_steps") else 50,
                    generator=torch.Generator(device="cpu").manual_seed(0),
                ).images[0]
                output_path = os.path.join(config.output.running_job_dirpath, "flux2-klein-quantized-test.png")
                image.save(output_path)
                logger.info(f"* Saved quantized inference result to {output_path}")
        else:
            logger.info("* Skipping generation and evaluation")
    else:
        logger.info(f"* Evaluating model {'(skipping generation)' if config.skip_gen else ''}")
        tools.logging.Formatter.indent_inc()
        results = config.eval.evaluate(pipeline, skip_gen=config.skip_gen, task=config.pipeline.task)
        tools.logging.Formatter.indent_dec()
        if results is not None:
            logger.info(f"* Saving results to {config.output.job_dirpath}")
            with open(config.output.get_running_job_path("results.json"), "w") as f:
                json.dump(results, f, indent=2, sort_keys=True)

    dist.barrier()
    if dist.is_main_process:
        config.output.unlock()
    return pipeline


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    argv = sys.argv[1:] or [
        "examples/diffusion/configs/model/flux2-klein.yaml",
        "examples/diffusion/configs/svdquant/int4.yaml",
        "examples/diffusion/configs/svdquant/gptq.yaml",
    ]
    config, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(argv)
    config.skip_eval = True
    config.save_model = "./svdquant_klein_4b_base_int4-r64/"
    config.quant.wgts.low_rank.rank = 64
    # __post_init__ 在解析时就已用 rank=32 生成了 cache/output 路径，
    # 这里改了 rank 后必须重新生成，否则会复用旧的 r32 缓存目录。
    if config.cache is not None and (
        config.quant.enabled_wgts or config.quant.enabled_ipts or config.quant.enabled_opts
    ):
        config.cache.dirpath = config.quant.generate_cache_dirpath(
            root=config.cache.root,
            shift=config.pipeline.shift_activations,
            default_dtype=config.pipeline.dtype,
        )
        config.cache.path = config.cache.dirpath.clone().add_children(f"{config.pipeline.name}.pt")
    config.output.dirname = config.generate_default_dirname()
    calib_dirname = config.quant.generate_calib_dirname() or "-"
    config.output.dirpath = os.path.join(
        config.output.root,
        "diffusion",
        config.pipeline.family,
        config.pipeline.name,
        *config.quant.generate_dirnames(default_dtype=config.pipeline.dtype)[:-1],
        calib_dirname,
        config.output.dirname,
    )
    assert isinstance(config, DiffusionPtqRunConfig)
    if len(unused_cfgs) > 0:
        tools.logging.warning(f"Unused configurations: {unused_cfgs}")
    if unused_args is not None:
        tools.logging.warning(f"Unused arguments: {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"
    try:
        main(config, logging_level=tools.logging.DEBUG)
    except Exception as e:
        tools.logging.Formatter.indent_reset()
        tools.logging.error("=== Error ===")
        tools.logging.error(traceback.format_exc())
        tools.logging.shutdown()
        traceback.print_exc()
        config.output.unlock(error=True)
        raise e
