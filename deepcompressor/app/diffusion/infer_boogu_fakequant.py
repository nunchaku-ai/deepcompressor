# -*- coding: utf-8 -*-
"""Run one Boogu edit sample with a saved DeepCompressor fake-quant transformer."""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from deepcompressor.app.diffusion.ptq_boogu import DEFAULT_ARGV, BooguPtqConfig, _load_transformer
from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.nn.patch import (
    replace_boogu_attention_with_fused_qkv,
    replace_boogu_feed_forward_with_fused_linear,
    remove_boogu_unfused_qkv,
    shift_boogu_silu_linear_inputs,
)
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.ptq import ptq


DEFAULT_CONFIG = DEFAULT_ARGV[-1]
DEFAULT_QUANT_DIR = "save_model/boogu-nvfp4-r64-gptq-s128-v11"
DEFAULT_SOURCE = "datasets/torch.bfloat16/flux2-klein-9b/fmeuler50-g4.0/qdiff/s128/samples/0284.png"
DEFAULT_PROMPT = (
    "Keep the young boy who is holding a kite in his hands. "
    "Change the kite's colour from blue and yellow to red and orange."
)
DEFAULT_OUTPUT = "outputs/boogu_fakequant/qdiff_edit_0284_red_orange_kite.png"


def _is_bypassed_qkv(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(prefix) for prefix in prefixes) and name.endswith(
        ("to_q", "to_k", "to_v")
    )


@torch.inference_mode()
def _load_bf16_qkv_weights(
    config: DiffusionPtqRunConfig,
    boogu_config: BooguPtqConfig,
    prefixes: tuple[str, ...],
    all_single_linears: bool = False,
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    model = _load_transformer(config, boogu_config, device="cpu")
    replace_boogu_attention_with_fused_qkv(model)
    replace_boogu_feed_forward_with_fused_linear(model)
    shift_boogu_silu_linear_inputs(model)
    weights = {
        name: (
            module.weight.detach().clone(),
            None if module.bias is None else module.bias.detach().clone(),
        )
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (
            _is_bypassed_qkv(name, prefixes)
            or (all_single_linears and name.startswith("single_stream_layers."))
        )
    }
    del model
    gc.collect()
    return weights


def _install_bf16_qkv_bypass(
    model: torch.nn.Module,
    weights: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
) -> list[torch.utils.hooks.RemovableHandle]:
    handles = []
    for name, module in model.named_modules():
        if name not in weights:
            continue
        weight_cpu, bias_cpu = weights[name]
        state: dict[str, torch.Tensor] = {}

        def pre_hook(
            _module,
            input_args,
            input_kwargs,
            *,
            state=state,
        ):
            state["raw"] = input_args[0]

        def post_hook(
            _module,
            input_args,
            input_kwargs,
            output,
            *,
            state=state,
            weight_cpu=weight_cpu,
            bias_cpu=bias_cpu,
        ):
            raw = state.pop("raw")
            weight = weight_cpu.to(device=raw.device, dtype=raw.dtype)
            bias = None if bias_cpu is None else bias_cpu.to(device=raw.device, dtype=raw.dtype)
            return F.linear(raw, weight, bias)

        handles.append(module.register_forward_pre_hook(pre_hook, prepend=True, with_kwargs=True))
        handles.append(module.register_forward_hook(post_hook, with_kwargs=True))
    return handles


def _parse_config(path: str) -> tuple[DiffusionPtqRunConfig, BooguPtqConfig]:
    parser = DiffusionPtqRunConfig.get_parser()
    parser.add_config(BooguPtqConfig, scope="boogu", prefix="boogu")
    config_paths = [*DEFAULT_ARGV[:-1], path]
    configs, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(config_paths)
    if unused_cfgs or unused_args is not None or unknown_args:
        raise ValueError(
            f"Invalid quant config: unused_cfgs={unused_cfgs}, unused_args={unused_args}, unknown_args={unknown_args}"
        )
    return configs[""], configs["boogu"]


@torch.inference_mode()
def _load_fakequant_transformer(
    config: DiffusionPtqRunConfig,
    boogu_config: BooguPtqConfig,
    quant_dir: Path,
    device: str,
):
    required = [quant_dir / name for name in ("smooth.pt", "branch.pt", "wgts.pt")]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing fake-quant checkpoint files: " + ", ".join(map(str, missing)))

    boogu_config.device = device
    model = _load_transformer(config, boogu_config, device=device)
    replace_boogu_attention_with_fused_qkv(model)
    replace_boogu_feed_forward_with_fused_linear(model)
    shift_boogu_silu_linear_inputs(model)
    model_struct = DiffusionModelStruct.construct(model)
    remove_boogu_unfused_qkv(model)

    model_struct = ptq(
        model_struct,
        config.quant,
        load_dirpath=quant_dir.as_posix(),
    )
    model_struct.module.eval()
    return model_struct.module


def main() -> None:
    ap = argparse.ArgumentParser(description="Boogu fake-quant image edit inference")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--quant-dir", default=DEFAULT_QUANT_DIR)
    ap.add_argument("--src", default=DEFAULT_SOURCE)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--dst", default=DEFAULT_OUTPUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--save-model",
        action="store_true",
        help="Save the rebuilt fake-quant transformer as <quant-dir>/model.pt.",
    )
    ap.add_argument(
        "--jobs",
        help=(
            "Optional JSON file containing a list of {src, prompt, dst, seed} jobs. "
            "The fake-quant model is loaded once for the entire batch."
        ),
    )
    ap.add_argument(
        "--bf16-qkv-bypass-prefix",
        action="append",
        default=[],
        help="Diagnostic only: run matching refiner *.attn.to_[qkv] projections in BF16.",
    )
    ap.add_argument(
        "--bf16-all-single-linears",
        action="store_true",
        help="Diagnostic only: run every Linear below single_stream_layers in BF16.",
    )
    args = ap.parse_args()

    config, boogu_config = _parse_config(args.config)
    quant_dir = Path(args.quant_dir).expanduser().resolve()
    bypass_prefixes = tuple(args.bf16_qkv_bypass_prefix)
    bypass_weights = (
        _load_bf16_qkv_weights(
            config,
            boogu_config,
            bypass_prefixes,
            all_single_linears=args.bf16_all_single_linears,
        )
        if bypass_prefixes or args.bf16_all_single_linears
        else {}
    )
    transformer = _load_fakequant_transformer(config, boogu_config, quant_dir, args.device)
    if args.save_model and not (quant_dir / "model.pt").exists():
        model_path = quant_dir / "model.pt"
        temporary_path = quant_dir / "model.pt.tmp"
        print(f"[fakequant] saving rebuilt model to {model_path}")
        torch.save(transformer.state_dict(), temporary_path)
        temporary_path.replace(model_path)
        print(f"[fakequant] saved rebuilt model to {model_path}")
    bypass_handles = _install_bf16_qkv_bypass(transformer, bypass_weights)
    if bypass_prefixes or args.bf16_all_single_linears:
        print(f"[fakequant] installed BF16 QKV bypass on {len(bypass_weights)} projections")

    from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

    pipe = BooguImageTurboPipeline.from_pretrained(
        boogu_config.model_path,
        transformer=None,
        torch_dtype=config.pipeline.dtype,
        trust_remote_code=True,
        local_files_only=boogu_config.local_files_only,
    )
    pipe.set_transformer(transformer)
    pipe.to(args.device)

    if args.jobs:
        jobs_path = Path(args.jobs).expanduser().resolve()
        jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("--jobs must contain a non-empty JSON list")
    else:
        jobs = [{"src": args.src, "prompt": args.prompt, "dst": args.dst, "seed": args.seed}]

    for index, job in enumerate(jobs, start=1):
        missing = {"src", "prompt", "dst"} - job.keys()
        if missing:
            raise ValueError(f"Job {index} is missing fields: {sorted(missing)}")
        src = Path(job["src"]).expanduser().resolve()
        dst = Path(job["dst"]).expanduser().resolve()
        seed = int(job.get("seed", args.seed))
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as opened_image:
            input_image = opened_image.convert("RGB")
        print(f"[fakequant] running job {index}/{len(jobs)}: {src.name}, seed={seed}")
        image = pipe(
            instruction=[job["prompt"]],
            input_image_paths=[[src.as_posix()]],
            input_images=[[input_image]],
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
            generator=torch.Generator(args.device).manual_seed(seed),
        ).images[0]
        image.save(dst)
        print(f"[fakequant] saved {dst}")
    for handle in bypass_handles:
        handle.remove()


if __name__ == "__main__":
    main()
