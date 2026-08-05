import typing as tp

import torch
import torch.nn as nn

from ..nn.grouping import iter_projection_groups, unite_shared_inputs
from ..nn.struct import DiffusionModelStruct
from .config import DiffusionQuantConfig

__all__ = ["get_needs_inputs_fn", "get_needs_outputs_fn", "wrap_joint_attn"]


def wrap_joint_attn(attn: nn.Module, /, *, indexes: int | tuple[int, ...] = 1) -> tp.Callable:
    if isinstance(indexes, int):

        def eval(*args, **kwargs) -> torch.Tensor:
            return attn(*args, **kwargs)[indexes]

    else:

        def eval(*args, **kwargs) -> tuple[torch.Tensor, ...]:
            tensors = attn(*args, **kwargs)
            result = torch.concat([tensors[i] for i in indexes], dim=-2)
            return result

    return eval


def get_needs_inputs_fn(
    model: DiffusionModelStruct, config: DiffusionQuantConfig
) -> tp.Callable[[str, nn.Module], bool]:
    """Get function that checks whether the module needs to cache inputs.

    Args:
        model (`DiffusionModelStruct`):
            The diffused model.
        config (`DiffusionQuantConfig`):
            The quantization configuration.

    Returns:
        `Callable[[str, nn.Module], bool]`:
            The function that checks whether the module needs to cache inputs.
    """

    needs_inputs_names = set()
    for group in unite_shared_inputs(iter_projection_groups(model)):
        needed = any(
            (config.enabled_wgts and config.wgts.is_enabled_for(key))
            or (config.enabled_ipts and config.ipts.is_enabled_for(key))
            for key in group.keys
        )
        if needed:
            # The group reads one tensor, cached under its owner, and a pass that measures the
            # group's error replays a module whose own input has to be cached as well.
            needs_inputs_names.add(group.input_cache_name)
            needs_inputs_names.add(group.eval_cache_name)

    def needs_inputs(name: str, module: nn.Module) -> bool:
        return name in needs_inputs_names

    return needs_inputs


def get_needs_outputs_fn(
    model: DiffusionModelStruct, config: DiffusionQuantConfig
) -> tp.Callable[[str, nn.Module], bool]:
    """Get function that checks whether the module needs to cache outputs.

    Args:
        model (`DiffusionModelStruct`):
            The diffused model.
        config (`DiffusionQuantConfig`):
            The quantization configuration.

    Returns:
        `Callable[[str, nn.Module], bool]`:
            The function that checks whether the module needs to cache outputs.
    """

    # TODO: Implement the function that checks whether the module needs to cache outputs.

    def needs_outputs(name: str, module: nn.Module) -> bool:
        return False

    return needs_outputs
