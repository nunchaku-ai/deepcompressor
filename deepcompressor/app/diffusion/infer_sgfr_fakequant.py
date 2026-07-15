# -*- coding: utf-8 -*-
"""Run SGFR with a DeepCompressor fake-quantized Flux2 Klein transformer."""

import argparse
import gc
from pathlib import Path

import torch
from PIL import Image, ImageOps

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.nn.patch import (
    replace_fused_linear_with_concat_linear,
    replace_up_block_conv_with_concat_conv,
    shift_input_activations,
)
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.ptq_sgfr import (
    DEFAULT_ARGV,
    SgfrPtqConfig,
    _configure_sgfr_calib,
    _load_sgfr_module,
)
from deepcompressor.app.diffusion.quant import (
    load_diffusion_weights_state_dict,
    quantize_diffusion_activations,
    smooth_diffusion,
)
from deepcompressor.utils import tools


DEFAULT_QUANT_DIR = Path("./svdquant_sgfr_klein_9b_nvfp4-r64")
DEFAULT_OUTPUT = Path("./outputs/sgfr_fakequant/E38C065E-C6E4-4C03-A6EF-8C30F5466635_fakequant.png")


def _prepare_1024(image: Image.Image, size: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    if image.size == (size, size):
        return image
    return ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _parse_quant_config() -> tuple[DiffusionPtqRunConfig, SgfrPtqConfig]:
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(SgfrPtqConfig, scope="sgfr", prefix="sgfr")
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(DEFAULT_ARGV)
    config, sgfr_config = configs[""], configs["sgfr"]
    assert isinstance(config, DiffusionPtqRunConfig)
    assert isinstance(sgfr_config, SgfrPtqConfig)
    config.quant.wgts.low_rank.rank = 64
    _configure_sgfr_calib(config)
    if unused_cfgs:
        tools.logging.warning(f"Unused configurations: {unused_cfgs}")
    if unused_args is not None:
        tools.logging.warning(f"Unused arguments: {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"
    return config, sgfr_config


@torch.inference_mode()
def _load_base_transformer(sgfr, device: str, dtype: torch.dtype):
    from diffusers import Flux2Transformer2DModel

    model = Flux2Transformer2DModel.from_pretrained(
        sgfr.MODEL_PATH.as_posix(),
        subfolder="transformer",
        local_files_only=True,
        torch_dtype=dtype,
    )
    model.requires_grad_(False)
    model.to(torch.device(device), dtype=dtype)
    model.eval()
    return model


@torch.inference_mode()
def _load_fakequant_transformer(config: DiffusionPtqRunConfig, sgfr_config: SgfrPtqConfig, quant_dir: Path):
    required = [quant_dir / "model.pt", quant_dir / "branch.pt", quant_dir / "smooth.pt"]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing fake-quant checkpoint files: " + ", ".join(map(str, missing)))

    sgfr = _load_sgfr_module(sgfr_config)
    model = _load_base_transformer(sgfr, device=sgfr_config.device, dtype=config.pipeline.dtype)
    replace_fused_linear_with_concat_linear(model)
    replace_up_block_conv_with_concat_conv(model)
    if config.pipeline.shift_activations:
        shift_input_activations(model)

    model_struct = DiffusionModelStruct.construct(model)
    smooth_cache = torch.load(quant_dir / "smooth.pt", map_location=sgfr_config.device)
    smooth_diffusion(model_struct, config.quant, smooth_cache=smooth_cache)
    del smooth_cache
    gc.collect()
    torch.cuda.empty_cache()

    load_diffusion_weights_state_dict(
        model_struct,
        config.quant,
        state_dict=torch.load(quant_dir / "model.pt", map_location=sgfr_config.device),
        branch_state_dict=torch.load(quant_dir / "branch.pt", map_location=sgfr_config.device),
    )
    quantize_diffusion_activations(model_struct, config.quant)
    model_struct.module.eval()
    return sgfr, model_struct.module


def _load_runtime_without_transformer(sgfr, transformer, device: str, dtype: torch.dtype) -> dict:
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    from torchvision import transforms
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    torch_device = torch.device(device)
    model_path = sgfr.MODEL_PATH.as_posix()

    precomputed_count = sgfr._load_precomputed_prompt_embeds(torch_device, dtype)
    if precomputed_count > 0:
        tokenizer = None
        text_encoder = None
        print(f"[text-encoder] skipped - using precomputed prompt embeds ({precomputed_count} entries)")
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, subfolder="tokenizer", local_files_only=True, trust_remote_code=True, use_fast=False
        )
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            model_path, subfolder="text_encoder", local_files_only=True, torch_dtype=dtype, trust_remote_code=True
        )
        text_encoder.requires_grad_(False)
        text_encoder.to(torch_device, dtype=dtype)

    vae = AutoencoderKLFlux2.from_pretrained(model_path, subfolder="vae", local_files_only=True)
    vae.requires_grad_(False)
    vae.to(torch_device, dtype=torch.float32)
    vae_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(torch_device)
    vae_bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(torch_device)

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        model_path, subfolder="scheduler", local_files_only=True
    )
    preprocess = transforms.Compose(
        [
            transforms.Resize(sgfr.DSIZE, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(sgfr.DSIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    classifier = sgfr._load_glass_classifier(torch_device) if sgfr.CLASSIFIER_ENABLED else None
    glass_seg = sgfr._load_glass_segment_model(torch_device) if sgfr.MASK_FUSION_ENABLED else None
    runtime = {
        "device": torch_device,
        "dtype": dtype,
        "tokenizer": tokenizer,
        "text_encoder": text_encoder,
        "vae": vae,
        "vae_bn_mean": vae_bn_mean,
        "vae_bn_std": vae_bn_std,
        "noise_scheduler": noise_scheduler,
        "transformer": transformer,
        "handle_guidance": getattr(transformer.config, "guidance_embeds", False),
        "preprocess": preprocess,
        "classifier": classifier,
        "classifier_enabled": sgfr.CLASSIFIER_ENABLED,
        "glass_seg": glass_seg,
        "mask_fusion_enabled": sgfr.MASK_FUSION_ENABLED,
        "lora_profile": "fused",
        "lora_specs": (),
        "lora_default_steps": 1,
    }
    sgfr._runtime = runtime
    return runtime


def main() -> None:
    ap = argparse.ArgumentParser(description="SGFR fake-quant single-image inference")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default=DEFAULT_OUTPUT.as_posix())
    ap.add_argument("--quant-dir", default=DEFAULT_QUANT_DIR.as_posix())
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--mask-fusion", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--classifier", action=argparse.BooleanOptionalAction, default=False)
    args = ap.parse_args()

    tools.logging.setup(level=tools.logging.INFO)
    config, sgfr_config = _parse_quant_config()
    sgfr_config.device = args.device
    sgfr_config.mask_fusion = args.mask_fusion
    sgfr_config.classifier = args.classifier

    quant_dir = Path(args.quant_dir).expanduser().resolve()
    sgfr, transformer = _load_fakequant_transformer(config, sgfr_config, quant_dir)
    _load_runtime_without_transformer(sgfr, transformer, device=args.device, dtype=config.pipeline.dtype)

    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    image = _prepare_1024(Image.open(src), sgfr.DSIZE)
    out = sgfr.run_inference(
        image=image,
        steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        device=args.device,
    )
    out.save(dst)
    print(f"[fakequant] saved {dst}")


if __name__ == "__main__":
    main()
