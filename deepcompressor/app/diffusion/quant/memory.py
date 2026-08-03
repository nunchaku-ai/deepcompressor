# -*- coding: utf-8 -*-
"""Memory helpers for diffusion quantization."""

import torch
import torch.nn as nn

from deepcompressor.nn.patch.linear import ShiftedLinear

__all__ = [
    "collect_activation_orig_weights",
    "get_orig_weight",
    "release_layer_orig_weights",
]


def _unwrap_weight_module(module: nn.Module) -> nn.Module:
    return module.linear if isinstance(module, ShiftedLinear) else module


def collect_activation_orig_weights(model) -> dict[str, torch.Tensor]:
    """Collect CPU original-weight snapshots needed by activation calibration."""
    if isinstance(model, nn.Module):
        from ..nn.struct import DiffusionModelStruct

        model = DiffusionModelStruct.construct(model)
    orig_state_dict: dict[str, torch.Tensor] = {}
    for _, module_name, module, _, _ in model.named_key_modules():
        module = _unwrap_weight_module(module)
        if hasattr(module, "weight") and module.weight is not None:
            orig_state_dict[f"{module_name}.weight"] = module.weight.detach().cpu().clone()
    return orig_state_dict


def get_orig_weight(
    orig_state_dict: dict[str, torch.Tensor],
    module_name: str,
    module: nn.Module,
) -> tuple[nn.Parameter, torch.Tensor]:
    module = _unwrap_weight_module(module)
    weight = module.weight
    orig_weight = orig_state_dict[f"{module_name}.weight"].to(device=weight.device, dtype=weight.dtype)
    return weight, orig_weight


def release_layer_orig_weights(orig_state_dict: dict[str, torch.Tensor], layer) -> None:
    if not orig_state_dict:
        return
    for _, module_name, _, _, _ in layer.named_key_modules():
        orig_state_dict.pop(f"{module_name}.weight", None)
