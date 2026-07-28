# -*- coding: utf-8 -*-
"""Teacher-forced local block error for Boogu BF16 versus fake quantization."""

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch

from deepcompressor.app.diffusion.diagnose_boogu_layer_error import (
    DEFAULT_CACHE,
    _metrics,
    _to_device,
)
from deepcompressor.app.diffusion.infer_boogu_fakequant import (
    DEFAULT_CONFIG,
    DEFAULT_QUANT_DIR,
    _load_fakequant_transformer,
    _install_bf16_qkv_bypass,
    _parse_config,
)
from deepcompressor.app.diffusion.nn.patch import (
    replace_boogu_attention_with_fused_qkv,
    replace_boogu_feed_forward_with_fused_linear,
    shift_boogu_silu_linear_inputs,
)
from deepcompressor.app.diffusion.ptq_boogu import _load_transformer


def _cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value


def _leaves(value: Any) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value]
    leaves = []
    if isinstance(value, (list, tuple)):
        for item in value:
            leaves.extend(_leaves(item))
    elif isinstance(value, dict):
        for item in value.values():
            leaves.extend(_leaves(item))
    return leaves


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--quant-dir", default=DEFAULT_QUANT_DIR)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="runs/boogu-local-error-0284-step0.json")
    parser.add_argument("--bf16-qkv-bypass-block", action="append", default=[])
    args = parser.parse_args()

    config, boogu_config = _parse_config(args.config)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    model_args = _to_device(cache["input_args"], args.device)
    model_kwargs = _to_device(cache["input_kwargs"], args.device)
    records: dict[str, dict[str, Any]] = {}
    detail_targets = {"double_stream_layers.0", "single_stream_layers.31"}
    detail_reference: dict[str, Any] = {}

    bf16 = _load_transformer(config, boogu_config, device=args.device)
    replace_boogu_attention_with_fused_qkv(bf16)
    replace_boogu_feed_forward_with_fused_linear(bf16)
    shift_boogu_silu_linear_inputs(bf16)
    bypass_blocks = tuple(args.bf16_qkv_bypass_block)
    bypass_weights = {
        name: (
            module.weight.detach().cpu().clone(),
            None if module.bias is None else module.bias.detach().cpu().clone(),
        )
        for name, module in bf16.named_modules()
        if isinstance(module, torch.nn.Linear)
        and any(name.startswith(block + ".") for block in bypass_blocks)
        and name.endswith(("attn.to_q", "attn.to_k", "attn.to_v"))
    }
    handles = []
    for group_name in ("double_stream_layers", "single_stream_layers"):
        for index, block in enumerate(getattr(bf16, group_name)):
            name = f"{group_name}.{index}"

            def pre_hook(_module, input_args, input_kwargs, *, name=name):
                records[name] = {"args": _cpu(input_args), "kwargs": _cpu(input_kwargs)}

            def post_hook(_module, input_args, input_kwargs, output, *, name=name):
                records[name]["output"] = _cpu(output)

            handles.append(block.register_forward_pre_hook(pre_hook, with_kwargs=True))
            handles.append(block.register_forward_hook(post_hook, with_kwargs=True))
            if name in detail_targets:
                for child_name, child in block.named_modules():
                    if not child_name:
                        continue
                    full_name = f"{name}.{child_name}"

                    def detail_hook(_module, _args, output, *, full_name=full_name):
                        detail_reference[full_name] = _cpu(output)

                    handles.append(child.register_forward_hook(detail_hook))
    bf16(*model_args, **model_kwargs)
    for handle in handles:
        handle.remove()
    del bf16
    gc.collect()
    torch.cuda.empty_cache()

    quant = _load_fakequant_transformer(config, boogu_config, Path(args.quant_dir).resolve(), args.device)
    bypass_handles = _install_bf16_qkv_bypass(quant, bypass_weights)
    metrics: dict[str, Any] = {}
    detail_metrics: dict[str, Any] = {}
    for group_name in ("double_stream_layers", "single_stream_layers"):
        for index, block in enumerate(getattr(quant, group_name)):
            name = f"{group_name}.{index}"
            record = records[name]
            local_args = _to_device(record["args"], args.device)
            local_kwargs = _to_device(record["kwargs"], args.device)
            detail_actual: dict[str, Any] = {}
            detail_handles = []
            if name in detail_targets:
                for child_name, child in block.named_modules():
                    if not child_name:
                        continue
                    full_name = f"{name}.{child_name}"

                    def detail_hook(_module, _args, output, *, full_name=full_name):
                        detail_actual[full_name] = _cpu(output)

                    detail_handles.append(child.register_forward_hook(detail_hook))
            actual = block(*local_args, **local_kwargs)
            for handle in detail_handles:
                handle.remove()
            reference_leaves = _leaves(record["output"])
            actual_leaves = _leaves(actual)
            metrics[name] = {
                str(leaf): _metrics(reference.float(), output.detach().float().cpu())
                for leaf, (reference, output) in enumerate(zip(reference_leaves, actual_leaves))
            }
            for full_name, actual_value in detail_actual.items():
                if full_name not in detail_reference:
                    continue
                refs = _leaves(detail_reference[full_name])
                outs = _leaves(actual_value)
                detail_metrics[full_name] = {
                    str(leaf): _metrics(reference.float(), output.float())
                    for leaf, (reference, output) in enumerate(zip(refs, outs))
                }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"cache": str(Path(args.cache).resolve()), "metrics": metrics, "detail_metrics": detail_metrics},
            indent=2,
        )
    )
    for handle in bypass_handles:
        handle.remove()
    print("name\tstream\trel_l2\tcosine\tmax_abs")
    for name, streams in metrics.items():
        for stream, row in streams.items():
            print(f"{name}\t{stream}\t{row['rel_l2']:.6g}\t{row['cosine']:.6g}\t{row['max_abs']:.6g}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
