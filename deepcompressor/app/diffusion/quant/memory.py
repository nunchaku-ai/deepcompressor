# -*- coding: utf-8 -*-
"""Memory helpers for diffusion quantization."""

import os

import torch
import torch.nn as nn

from deepcompressor.nn.patch.linear import ShiftedLinear
from deepcompressor.utils import tools

from ..dist import atomic_torch_save
from .file_cache import make_file_cache_dir, remove_file_cache_dir

__all__ = [
    "collect_activation_orig_weights",
    "get_orig_weight",
    "release_layer_orig_weights",
]


def _unwrap_weight_module(module: nn.Module) -> nn.Module:
    return module.linear if isinstance(module, ShiftedLinear) else module


def _collect(model, *, copy: bool = True) -> dict[str, torch.Tensor]:
    orig_state_dict: dict[str, torch.Tensor] = {}
    for _, module_name, module, _, _ in model.named_key_modules():
        module = _unwrap_weight_module(module)
        if hasattr(module, "weight") and module.weight is not None:
            weight = module.weight.detach()
            orig_state_dict[f"{module_name}.weight"] = weight.cpu().clone() if copy else weight
    return orig_state_dict


def _weights_live_on_the_host(model) -> bool:
    """Whether the model's own weights are already the host copy this snapshot would make.

    With the blocks streamed, a block sits on the host between the passes that run it and only
    travels for the one working on it. Copying it again doubles the model's footprint in host
    memory for nothing: what the snapshot is for is surviving the weight swap that activation
    calibration performs, and that swap rebinds ``weight.data`` rather than writing through it,
    so the tensor the snapshot names stays exactly what it was.
    """
    for _, _module_name, module, _, _ in model.named_key_modules():
        module = _unwrap_weight_module(module)
        if hasattr(module, "weight") and module.weight is not None:
            return module.weight.device.type == "cpu"
    return False


def collect_activation_orig_weights(model, dist=None) -> dict[str, torch.Tensor]:
    """Collect CPU original-weight snapshots needed by activation calibration.

    The snapshot is the size of the model and identical on every rank, so under a
    distributed run it is written once and mapped back read-only everywhere. The backing
    file is unlinked as soon as every rank has mapped it; the mappings stay valid, so the
    space is reclaimed when the last rank drops the snapshot.

    When the weights are already on the host -- which is where the blocks live once they are
    streamed -- the snapshot names them instead of copying them. For a model large enough to
    have needed streaming that is the difference between one copy in host memory and two.
    """
    if isinstance(model, nn.Module):
        from ..nn.struct import DiffusionModelStruct

        model = DiffusionModelStruct.construct(model)
    if _weights_live_on_the_host(model):
        return _collect(model, copy=False)
    if dist is None or not dist.is_distributed:
        return _collect(model)
    logger = tools.logging.getLogger(__name__)
    dirpath = make_file_cache_dir(dist, env_var="DEEPCOMPRESSOR_ORIG_WEIGHTS_FILE_CACHE_DIR", prefix="orig-weights-")
    path = os.path.join(dirpath, "orig-weights.pt")
    if dist.is_main_process:
        orig_state_dict = _collect(model)
        logger.debug("- Publishing %d original weights to %s", len(orig_state_dict), path)
        atomic_torch_save(orig_state_dict, path)
        orig_state_dict.clear()
        del orig_state_dict
    dist.barrier()
    shared = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    dist.barrier()
    if dist.is_main_process:
        remove_file_cache_dir(dirpath)
    return shared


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
