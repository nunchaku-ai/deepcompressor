# -*- coding: utf-8 -*-
"""Post-training quantization of a pipeline's text encoders, out of the driver's way.

This is the one place the diffusion driver reaches into the LLM stack; keeping the imports
here means loading `ptq.py` no longer drags the whole LLM quantization machinery in.
"""

import os
import typing as tp

import torch

from deepcompressor.app.llm.nn.patch import patch_attention, patch_gemma_rms_norm
from deepcompressor.app.llm.ptq import ptq as llm_ptq
from deepcompressor.utils import tools

from .config import DiffusionPtqRunConfig

__all__ = ["quantize_text_encoders"]


def quantize_text_encoders(
    pipeline: tp.Any,
    config: DiffusionPtqRunConfig,
    *,
    save_dirpath: str,
    save_model: bool,
    deferred_pipeline_move: bool,
    target_device: torch.device,
) -> None:
    """Quantize every text encoder the pipeline declares, replacing each on the pipeline.

    Each encoder saves under its own ``encoder`` directory beside the denoiser's cache;
    the path is derived from ``save_dirpath`` per encoder rather than accumulated, so a
    pipeline with two encoders does not nest the second under ``encoder/encoder``.
    """
    logger = tools.logging.getLogger(__name__)
    if isinstance(pipeline, torch.nn.Module):
        raise TypeError("Text encoder PTQ requires a diffusion pipeline")
    for encoder_name, encoder, tokenizer in config.pipeline.extract_text_encoders(pipeline):
        logger.info(f"* Post-training quantizing the text encoder {encoder_name}")
        if deferred_pipeline_move:
            encoder = encoder.to(target_device)
            setattr(pipeline, encoder_name, encoder)
        patch_attention(encoder)
        patch_gemma_rms_norm(encoder)
        setattr(
            pipeline,
            encoder_name,
            llm_ptq(
                encoder,
                tokenizer,
                config.text,
                cache=config.text_cache,
                load_dirpath=os.path.join(config.load_from, "encoder") if config.load_from else "",
                save_dirpath=os.path.join(save_dirpath, "encoder"),
                copy_on_save=config.copy_on_save,
                save_model=save_model,
            ),
        )
