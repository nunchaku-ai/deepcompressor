# -*- coding: utf-8 -*-
"""PTQ quantization script for StrongGlassReflectionRemoval's Flux2 Klein model.

Usage:
    python -m deepcompressor.app.diffusion.ptq_sgfr
"""

import gc
import importlib.util
import os
import pprint
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from omniconfig import configclass
from torch import nn

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.nn.patch import (
    replace_fused_linear_with_concat_linear,
    replace_up_block_conv_with_concat_conv,
    shift_input_activations,
)
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.ptq import ptq
from deepcompressor.utils import tools

__all__ = ["main"]


REPO_ROOT = Path(__file__).resolve().parents[3]
SGFR_PIPELINE_PATH = REPO_ROOT / "strongglassreflectionremoval" / "src" / "glass_removal_pipeline.py"
SGFR_PROJECT_ROOT = SGFR_PIPELINE_PATH.parent.parent
SGFR_MODELS_DIR = SGFR_PROJECT_ROOT / "models"
KLEIN_CACHE_NAME = "models--black-forest-labs--FLUX.2-klein-9B"
SGFR_KLEIN_CACHE_DIR = SGFR_MODELS_DIR / KLEIN_CACHE_NAME
DEFAULT_KLEIN_CACHE_DIR = Path("/root/models--black-forest-labs--FLUX.2-klein-9B")
DEFAULT_ARGV = [
    "examples/diffusion/configs/model/flux2-klein-9b-distilled.yaml",
    "examples/diffusion/configs/svdquant/nvfp4.yaml",
    "examples/diffusion/configs/svdquant/gptq.yaml",
]


@configclass
@dataclass
class SgfrPtqConfig:
    """SGFR-specific paths and runtime options."""

    model_root: str = SGFR_MODELS_DIR.as_posix()
    klein_cache_dir: str = DEFAULT_KLEIN_CACHE_DIR.as_posix()
    device: str = "cuda:0"
    merge_lora: bool = True
    classifier: bool = False
    mask_fusion: bool = False


def _bool_env(value: bool) -> str:
    return "1" if value else "0"


def _prepare_sgfr_import(klein_cache_dir: Path) -> None:
    if not klein_cache_dir.is_dir():
        raise FileNotFoundError(f"Klein cache dir not found: {klein_cache_dir}")

    SGFR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if SGFR_KLEIN_CACHE_DIR.exists() or SGFR_KLEIN_CACHE_DIR.is_symlink():
        if SGFR_KLEIN_CACHE_DIR.resolve() == klein_cache_dir.resolve():
            return
        raise FileExistsError(
            f"{SGFR_KLEIN_CACHE_DIR} already exists and does not point to {klein_cache_dir}. "
            "Remove it or set sgfr.klein_cache_dir to the matching Klein cache dir."
        )
    SGFR_KLEIN_CACHE_DIR.symlink_to(klein_cache_dir, target_is_directory=True)


def _load_sgfr_module(sgfr_config: SgfrPtqConfig):
    model_root_path = Path(sgfr_config.model_root).expanduser().resolve()
    klein_cache_path = Path(sgfr_config.klein_cache_dir).expanduser().resolve()
    _prepare_sgfr_import(klein_cache_path)

    os.environ["CLASSIFIER"] = _bool_env(sgfr_config.classifier)
    os.environ["MASK_FUSION"] = _bool_env(sgfr_config.mask_fusion)

    module_name = "sgfr_glass_removal_pipeline_for_ptq"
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
    sgfr.CLASSIFIER_ENABLED = sgfr_config.classifier
    sgfr.MASK_FUSION_ENABLED = sgfr_config.mask_fusion
    sgfr._runtime = None
    sgfr._prompt_cache.clear()
    return sgfr


def _merge_and_unload_lora(model: nn.Module, sgfr) -> None:
    adapter_names = [spec.name for spec in sgfr.LORA_PROFILES["distill_1step"].specs]
    model.fuse_lora(adapter_names=adapter_names)
    model.unload_lora()


def _load_sgfr_transformer_only(
    sgfr,
    device: str,
    dtype: torch.dtype,
) -> nn.Module:
    from diffusers import Flux2Transformer2DModel
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file

    profile_name, profile = sgfr.resolve_profile("distill_1step")
    lora_specs = profile.specs
    for spec in lora_specs:
        if not spec.path.exists():
            raise FileNotFoundError(
                f"LoRA '{spec.name}' weights missing: {spec.path} (profile={profile_name})"
            )

    model_path = sgfr.MODEL_PATH.as_posix()
    transformer = Flux2Transformer2DModel.from_pretrained(
        model_path,
        subfolder="transformer",
        local_files_only=True,
        torch_dtype=dtype,
    )
    transformer.requires_grad_(False)

    for spec in lora_specs:
        cfg = LoraConfig(
            r=spec.rank,
            lora_alpha=spec.alpha,
            init_lora_weights="gaussian",
            target_modules=list(spec.target_modules),
        )
        transformer.add_adapter(cfg, adapter_name=spec.name)
        state = load_file(spec.path.as_posix())
        set_peft_model_state_dict(transformer, state, adapter_name=spec.name)
    if len(lora_specs) > 1:
        transformer.set_adapters([spec.name for spec in lora_specs])

    transformer.to(torch.device(device), dtype=dtype)
    transformer.eval()
    return transformer


def _resolve_save_options(config: DiffusionPtqRunConfig) -> tuple[str, bool]:
    save_dirpath = os.path.join(config.output.running_job_dirpath, "cache")
    if not config.save_model:
        return save_dirpath, False
    if config.save_model.lower() in ("false", "none", "null", "nil"):
        return save_dirpath, False
    if config.save_model.lower() in ("true", "default"):
        return os.path.join(config.output.running_job_dirpath, "model"), True
    return config.save_model, True


def _configure_sgfr_calib(config: DiffusionPtqRunConfig) -> None:
    config.pipeline.name = "flux2-klein-9b-distilled-sgfr"
    config.pipeline.family = "flux2"
    config.eval.num_steps = 1
    config.eval.guidance_scale = 1.0
    config.eval.protocol = "fmeuler1-g1.0"
    config.quant.calib.data = "sgfr"
    config.quant.calib.num_samples = 128
    config.quant.calib.smooth_num_samples = 128
    config.quant.calib.path = os.path.abspath(
        os.path.expanduser(
            f"datasets/{config.pipeline.dtype}/flux2-klein-9b-distilled/"
            f"{config.eval.protocol}/sgfr/s512"
        )
    )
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


def main(
    config: DiffusionPtqRunConfig,
    sgfr_config: SgfrPtqConfig,
    logging_level: int = tools.logging.DEBUG,
) -> SimpleNamespace:
    """Post-training quantization of SGFR's fused Flux2 Klein transformer."""
    config.output.lock()
    config.dump(path=config.output.get_running_job_path("config.yaml"))
    tools.logging.setup(path=config.output.get_running_job_path("run.log"), level=logging_level)
    logger = tools.logging.getLogger(__name__)

    logger.info("=== Configurations ===")
    tools.logging.info(config.formatted_str(), logger=logger)
    logger.info("=== SGFR Configurations ===")
    tools.logging.info(pprint.pformat(sgfr_config, indent=2, width=120), logger=logger)
    logger.info("=== Dumped Configurations ===")
    tools.logging.info(pprint.pformat(config.dump(), indent=2, width=120), logger=logger)
    logger.info("=== Output Directory ===")
    logger.info(config.output.job_dirpath)

    logger.info("=== Start Quantizing SGFR ===")
    tools.logging.Formatter.indent_inc()
    sgfr = _load_sgfr_module(sgfr_config)
    logger.info("* Loading SGFR transformer only")
    model = _load_sgfr_transformer_only(sgfr, device=sgfr_config.device, dtype=config.pipeline.dtype)
    if sgfr_config.merge_lora:
        logger.info("* Fusing SGFR LoRA adapters into transformer")
        _merge_and_unload_lora(model, sgfr)
    logger.info("* Patching transformer modules for DeepCompressor")
    replace_fused_linear_with_concat_linear(model)
    replace_up_block_conv_with_concat_conv(model)
    if config.pipeline.shift_activations:
        shift_input_activations(model)
    pipeline = SimpleNamespace(transformer=model)
    model_struct = DiffusionModelStruct.construct(model)
    logger.info(f"Model config: {model_struct.config}")
    tools.logging.Formatter.indent_dec()

    save_dirpath, save_model = _resolve_save_options(config)
    model_struct = ptq(
        model_struct,
        config.quant,
        cache=config.cache,
        load_dirpath=config.load_from,
        save_dirpath=save_dirpath,
        copy_on_save=config.copy_on_save,
        save_model=save_model,
    )
    pipeline.transformer = model_struct.module

    if config.skip_eval:
        logger.info("* Skipping generation and evaluation")
    else:
        logger.warning("* SGFR PTQ does not support standard prompt evaluation; skipping evaluation")

    config.output.unlock()
    return pipeline


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(SgfrPtqConfig, scope="sgfr", prefix="sgfr")
    argv = sys.argv[1:] or DEFAULT_ARGV
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(argv)
    config, sgfr_config = configs[""], configs["sgfr"]
    assert isinstance(config, DiffusionPtqRunConfig)
    assert isinstance(sgfr_config, SgfrPtqConfig)
    config.skip_eval = True
    config.save_model = "./svdquant_sgfr_klein_9b_nvfp4-r256/"
    config.quant.wgts.low_rank.rank = 256
    _configure_sgfr_calib(config)
    if len(unused_cfgs) > 0:
        tools.logging.warning(f"Unused configurations: {unused_cfgs}")
    if unused_args is not None:
        tools.logging.warning(f"Unused arguments: {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"
    try:
        main(config, sgfr_config, logging_level=tools.logging.DEBUG)
    except Exception as e:
        tools.logging.Formatter.indent_reset()
        tools.logging.error("=== Error ===")
        tools.logging.error(traceback.format_exc())
        tools.logging.shutdown()
        traceback.print_exc()
        config.output.unlock(error=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise e
