# -*- coding: utf-8 -*-
"""Compare Boogu BF16 and fake-quant activations on one cached transformer call."""

import argparse
import fnmatch
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from deepcompressor.app.diffusion.infer_boogu_fakequant import (
    DEFAULT_CONFIG,
    DEFAULT_QUANT_DIR,
    _load_fakequant_transformer,
    _parse_config,
)
from deepcompressor.app.diffusion.nn.patch import (
    replace_boogu_attention_with_fused_qkv,
    replace_boogu_feed_forward_with_fused_linear,
    shift_boogu_silu_linear_inputs,
)
from deepcompressor.app.diffusion.ptq_boogu import _load_transformer
from deepcompressor.utils.hooks import AccumBranchHook


DEFAULT_CACHE = (
    "datasets/torch.bfloat16/boogu-image-0.1-edit-turbo/dmd4-g1.0/"
    "qdiff-edit/s128/caches/0284-00000-0.pt"
)


def _to_device(value: Any, device: str) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _tensor_leaves(value: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    if torch.is_tensor(value):
        return {prefix or "value": value}
    leaves: dict[str, torch.Tensor] = {}
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            leaves.update(_tensor_leaves(item, f"{prefix}.{index}" if prefix else str(index)))
    elif isinstance(value, dict):
        for key, item in value.items():
            leaves.update(_tensor_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
    elif hasattr(value, "to_tuple"):
        leaves.update(_tensor_leaves(value.to_tuple(), prefix))
    return leaves


def _capture(
    model: torch.nn.Module,
    args: list[Any],
    kwargs: dict[str, Any],
    detail_prefixes: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    captures: dict[str, torch.Tensor] = {}
    handles = []

    def register(name: str, module: torch.nn.Module) -> None:
        def hook(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            for suffix, tensor in _tensor_leaves(output).items():
                captures[f"{name}:{suffix}"] = tensor.detach().float().cpu()

        handles.append(module.register_forward_hook(hook))

    def register_linear_parts(name: str, module: torch.nn.Linear) -> None:
        state: dict[str, torch.Tensor] = {}

        def pre_hook(_module: torch.nn.Module, input_args: tuple[Any, ...]) -> None:
            state["input"] = input_args[0].detach()
            captures[f"{name}:@input"] = input_args[0].detach().float().cpu()

        def post_hook(_module: torch.nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
            base = F.linear(state.pop("input"), module.weight, module.bias)
            captures[f"{name}:@base"] = base.detach().float().cpu()

        # These are appended after the smoother and low-rank hooks. The pre-hook
        # therefore observes the tensor actually consumed by both branches.
        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook))
        branch_hooks = [
            hook for hook in module._forward_pre_hooks.values() if isinstance(hook, AccumBranchHook)
        ]
        if len(branch_hooks) > 1:
            raise RuntimeError(f"Expected at most one low-rank hook on {name}, got {len(branch_hooks)}")
        if branch_hooks:
            branch = branch_hooks[0].branch

            def branch_pre(_module: torch.nn.Module, branch_args: tuple[Any, ...]) -> None:
                captures[f"{name}:@branch_input"] = branch_args[0].detach().float().cpu()

            def branch_post(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                captures[f"{name}:@branch"] = output.detach().float().cpu()

            handles.append(branch.register_forward_pre_hook(branch_pre))
            handles.append(branch.register_forward_hook(branch_post))

    for group_name in (
        "context_refiner",
        "noise_refiner",
        "ref_img_refiner",
        "double_stream_layers",
        "single_stream_layers",
    ):
        for index, block in enumerate(getattr(model, group_name, ())):
            register(f"{group_name}.{index}", block)
    register("norm_out", model.norm_out)
    register("transformer", model)
    already_registered = {
        "norm_out",
        "transformer",
        *(
            f"{group_name}.{index}"
            for group_name in (
                "context_refiner",
                "noise_refiner",
                "ref_img_refiner",
                "double_stream_layers",
                "single_stream_layers",
            )
            for index, _block in enumerate(getattr(model, group_name, ()))
        ),
    }
    for name, module in model.named_modules():
        if name and name not in already_registered and any(
            name == prefix or name.startswith(prefix + ".") for prefix in detail_prefixes
        ):
            register(name, module)
            if isinstance(module, torch.nn.Linear):
                register_linear_parts(name, module)
    try:
        model(*args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return captures


def _metrics(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, Any]:
    if reference.shape != actual.shape:
        return {"shape_ref": list(reference.shape), "shape_quant": list(actual.shape)}
    ref = reference.reshape(-1).double()
    out = actual.reshape(-1).double()
    diff = out - ref
    ref_norm = torch.linalg.vector_norm(ref)
    out_norm = torch.linalg.vector_norm(out)
    denom = (ref_norm * out_norm).clamp_min(1e-30)
    return {
        "shape": list(reference.shape),
        "rel_l2": (torch.linalg.vector_norm(diff) / ref_norm.clamp_min(1e-30)).item(),
        "cosine": (torch.dot(ref, out) / denom).item(),
        "max_abs": diff.abs().max().item(),
        "ref_rms": ref.square().mean().sqrt().item(),
        "quant_rms": out.square().mean().sqrt().item(),
        "ref_nan": int(torch.isnan(ref).sum().item()),
        "quant_nan": int(torch.isnan(out).sum().item()),
        "ref_inf": int(torch.isinf(ref).sum().item()),
        "quant_inf": int(torch.isinf(out).sum().item()),
    }


def _move_branches_after_activation_quant(model: torch.nn.Module) -> int:
    """Diagnostic-only: make low-rank branches consume the same input as the base Linear."""
    moved = 0
    for module in model.modules():
        branch_items = [
            (key, hook)
            for key, hook in module._forward_pre_hooks.items()
            if isinstance(hook, AccumBranchHook)
        ]
        for key, hook in branch_items:
            del module._forward_pre_hooks[key]
            module._forward_pre_hooks[key] = hook
            moved += 1
    return moved


def _is_bypassed_qkv(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(prefix) for prefix in prefixes) and name.endswith(
        ("to_q", "to_k", "to_v")
    )


def _install_bf16_qkv_bypass(
    model: torch.nn.Module,
    weights: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
) -> list[Any]:
    handles = []
    for name, module in model.named_modules():
        if name not in weights:
            continue
        weight_cpu, bias_cpu = weights[name]
        state: dict[str, torch.Tensor] = {}

        def pre_hook(
            _module: torch.nn.Module,
            input_args: tuple[Any, ...],
            _input_kwargs: dict[str, Any],
            *,
            state: dict[str, torch.Tensor] = state,
        ) -> None:
            state["raw"] = input_args[0]

        def post_hook(
            _module: torch.nn.Module,
            _input_args: tuple[Any, ...],
            _input_kwargs: dict[str, Any],
            _output: Any,
            *,
            state: dict[str, torch.Tensor] = state,
            weight_cpu: torch.Tensor = weight_cpu,
            bias_cpu: torch.Tensor | None = bias_cpu,
        ) -> torch.Tensor:
            raw = state.pop("raw")
            weight = weight_cpu.to(device=raw.device, dtype=raw.dtype)
            bias = None if bias_cpu is None else bias_cpu.to(device=raw.device, dtype=raw.dtype)
            return F.linear(raw, weight, bias)

        handles.append(module.register_forward_pre_hook(pre_hook, prepend=True, with_kwargs=True))
        handles.append(module.register_forward_hook(post_hook, with_kwargs=True))
    return handles


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--quant-dir", default=DEFAULT_QUANT_DIR)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="runs/boogu-layer-error-0284-step0.json")
    parser.add_argument(
        "--detail-prefix",
        action="append",
        default=[],
        help="Also hook every submodule below this model path (repeatable).",
    )
    parser.add_argument("--branch-after-activation", action="store_true")
    parser.add_argument(
        "--bf16-qkv-bypass-prefix",
        action="append",
        default=[],
        help="Replace matching *.attn.to_[qkv] outputs with BF16 projections using raw inputs.",
    )
    parser.add_argument(
        "--bf16-linear-bypass-suffix",
        action="append",
        default=[],
        help="Also bypass single-stream Linear modules matching this suffix.",
    )
    parser.add_argument("--bf16-all-single-linears", action="store_true")
    parser.add_argument("--bf16-all-double-linears", action="store_true")
    parser.add_argument(
        "--bf16-linear-bypass-glob",
        action="append",
        default=[],
        help="Bypass Linear module names matching this shell-style pattern.",
    )
    args = parser.parse_args()

    config, boogu_config = _parse_config(args.config)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    input_args = _to_device(cache["input_args"], args.device)
    input_kwargs = _to_device(cache["input_kwargs"], args.device)

    print("[1/2] loading and running BF16 transformer", flush=True)
    boogu_config.device = args.device
    bf16 = _load_transformer(config, boogu_config, device=args.device)
    replace_boogu_attention_with_fused_qkv(bf16)
    replace_boogu_feed_forward_with_fused_linear(bf16)
    shift_boogu_silu_linear_inputs(bf16)
    bypass_prefixes = tuple(args.bf16_qkv_bypass_prefix)
    bypass_suffixes = tuple(args.bf16_linear_bypass_suffix)
    bypass_globs = tuple(args.bf16_linear_bypass_glob)
    bypass_weights = {
        name: (
            module.weight.detach().cpu().clone(),
            None if module.bias is None else module.bias.detach().cpu().clone(),
        )
        for name, module in bf16.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (
            _is_bypassed_qkv(name, bypass_prefixes)
            or (name.startswith("single_stream_layers.") and name.endswith(bypass_suffixes))
            or (args.bf16_all_single_linears and name.startswith("single_stream_layers."))
            or (args.bf16_all_double_linears and name.startswith("double_stream_layers."))
            or any(fnmatch.fnmatchcase(name, pattern) for pattern in bypass_globs)
        )
    }
    detail_prefixes = tuple(args.detail_prefix)
    reference = _capture(bf16, input_args, input_kwargs, detail_prefixes)
    del bf16
    gc.collect()
    torch.cuda.empty_cache()

    print("[2/2] loading and running fake-quant transformer", flush=True)
    quant = _load_fakequant_transformer(
        config, boogu_config, Path(args.quant_dir).expanduser().resolve(), args.device
    )
    if args.branch_after_activation:
        print(
            f"moved {_move_branches_after_activation_quant(quant)} branch pre-hooks after activation quant",
            flush=True,
        )
    bypass_handles = _install_bf16_qkv_bypass(quant, bypass_weights)
    if (
        bypass_prefixes
        or bypass_suffixes
        or bypass_globs
        or args.bf16_all_single_linears
        or args.bf16_all_double_linears
    ):
        print(f"installed BF16 QKV bypass on {len(bypass_weights)} projections", flush=True)
    actual = _capture(quant, input_args, input_kwargs, detail_prefixes)
    for handle in bypass_handles:
        handle.remove()
    rows = {name: _metrics(reference[name], actual[name]) for name in reference.keys() & actual.keys()}
    missing = {"only_reference": sorted(reference.keys() - actual.keys()), "only_quant": sorted(actual.keys() - reference.keys())}
    payload = {
        "cache": str(Path(args.cache).resolve()),
        "quant_dir": str(Path(args.quant_dir).resolve()),
        "bf16_qkv_bypass": sorted(bypass_weights),
        "metrics": rows,
        "missing": missing,
        "quant_only": {
            name: {
                "shape": list(tensor.shape),
                "rms": tensor.double().square().mean().sqrt().item(),
                "max_abs": tensor.double().abs().max().item(),
                "nan": int(torch.isnan(tensor).sum().item()),
            }
            for name, tensor in actual.items()
            if name not in reference
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {output}", flush=True)
    print("name\trel_l2\tcosine\tmax_abs\tquant_nan", flush=True)
    for name in sorted(rows):
        row = rows[name]
        if "rel_l2" in row:
            print(
                f"{name}\t{row['rel_l2']:.6g}\t{row['cosine']:.6g}\t"
                f"{row['max_abs']:.6g}\t{row['quant_nan']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
