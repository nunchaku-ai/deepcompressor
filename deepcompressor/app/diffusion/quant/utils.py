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


def report_unkeyed_modules(model, logger=None) -> list[tuple[str, int]]:
    """Name the weighted modules no key reaches, which is to say the ones that stay in bf16.

    A module is quantized because a key names it. One that no key reaches is not an error and is
    sometimes deliberate -- the first and last projections usually are -- but it is never visible:
    it produces no setting, no hook, no line in the log, and the checkpoint that ships is quietly
    part full precision. A model can carry tens of millions of parameters that way, in projections
    that look quantized in every summary because nothing ever counted the ones that are not.

    Args:
        model (`DiffusionModelStruct`):
            The model, already constructed.
        logger (`logging.Logger` or `None`, *optional*, defaults to `None`):
            Where to report. Nothing is logged when this is `None`.

    Returns:
        `list[tuple[str, int]]`:
            The unkeyed modules and their parameter counts, largest first.
    """
    import torch.nn as nn

    from deepcompressor.nn.patch.linear import ShiftedLinear

    keyed: set[int] = set()
    for _key, _name, module, _parent, _field in model.named_key_modules():
        keyed.add(id(module.linear if isinstance(module, ShiftedLinear) else module))
    unkeyed: list[tuple[str, int]] = []
    for name, module in model.module.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)) or id(module) in keyed:
            continue
        if getattr(module, "weight", None) is None:
            continue
        # The inner linear of a wrapper is reported through the wrapper, not twice.
        if isinstance(getattr(module, "_deepcompressor_wrapper", None), nn.Module):
            continue
        unkeyed.append((name, module.weight.numel()))
    unkeyed.sort(key=lambda item: -item[1])
    if logger is not None and unkeyed:
        total = sum(count for _, count in unkeyed)
        logger.warning(
            "- %d weighted module(s) are not covered by any quantization key and will stay in "
            "full precision (%.1fM parameters): %s%s",
            len(unkeyed),
            total / 1e6,
            ", ".join(name for name, _ in unkeyed[:6]),
            " and others" if len(unkeyed) > 6 else "",
        )
    return unkeyed
