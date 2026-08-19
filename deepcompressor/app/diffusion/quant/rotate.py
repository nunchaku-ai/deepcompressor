# -*- coding: utf-8 -*-
"""Rotations for diffusion model quantization.

Two unrelated mechanisms live here. `rotate_diffusion` is the model-wide stage: one full-width
Hadamard per hidden dimension, folded before smoothing, driven by ``quant.rotation``. The block
Hadamard rotation below is the other: a ``G x G`` rotation of every ``G``-wide block of a target's
input channels, applied at the quantization boundary -- after smoothing, before the low-rank
branch, the range search and GPTQ -- driven by ``quant.wgts.rotation`` and recorded per module in
``rotate.pt`` so that a rebuild installs exactly what calibration installed.
"""

import contextlib
import gc
import typing as tp
import zlib

import torch
import torch.nn as nn
from tqdm import tqdm

from deepcompressor.calib.rotate import (
    BlockHadamardHook,
    block_hadamard_matrix,
    fold_block_hadamard,
    get_rotation_matrix,
    hadamard_in_channels,
    hook_block_hadamard,
    rotate_in_channels,
    rotate_out_channels,
    settle_input_hook_order,
)
from deepcompressor.utils import tools

from ..nn.grouping import iter_projection_groups, unite_shared_inputs
from ..nn.struct import DiffusionModelStruct
from .config import DiffusionQuantConfig
from .layer_visit import build_apply_residency

__all__ = [
    "rotate_diffusion",
    "RotationRecord",
    "plan_diffusion_weight_rotation",
    "rotate_diffusion_weights",
    "apply_diffusion_rotation_runtime",
    "find_block_hadamard_hook",
]


@torch.inference_mode()
def rotate_diffusion(  # noqa: C901
    model: DiffusionModelStruct, /, config: DiffusionQuantConfig
):
    """Rotate the weights of the diffusion model.

    Args:
        model (`PreTrainedModel` or `LlmStruct`):
            Model to be rotated.
        config (`QuantRotationConfig`):
            Rotation configuration.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    devices: dict[str, torch.device] = {}
    dtypes: dict[str, torch.dtype] = {}
    linears: dict[str, torch.nn.Linear] = {}
    size: float = 0
    for n, m in model.module.named_modules():
        if isinstance(m, torch.nn.Linear):
            devices[n] = m.weight.device
            dtypes[n] = m.weight.dtype
            linears[n] = m
            size += m.weight.numel() / 1e9
    for linear in linears.values():
        linear.to(dtype=torch.float32, device="cpu" if size > 30 else None)

    logger = tools.logging.getLogger(f"{__name__}.Rotate")
    head_rotation = None
    for transformer_block in model.iter_transformer_block_structs():
        logger.debug(f"- Rotating {transformer_block.name}")
        tools.logging.Formatter.indent_inc()
        for attn in transformer_block.iter_attention_structs():
            if attn.qkv_proj_key in config.rotation.transforms:
                if attn.qkv_proj_key not in config.wgts.skips or attn.qkv_proj_key not in config.ipts.skips:
                    logger.debug(f"- Hadamard transform on {attn.name}.qkv_proj (in)")
                    hadamard_in_channels(
                        attn.qkv_proj, dtype=dtypes[attn.q_proj_name], device=devices[attn.q_proj_name]
                    )
            if not attn.is_self_attn() and attn.add_qkv_proj_key in config.rotation.transforms:
                if attn.add_qkv_proj_key not in config.wgts.skips or attn.add_qkv_proj_key not in config.ipts.skips:
                    logger.debug(f"- Hadamard transform on {attn.name}.add_qkv_proj (in)")
                    hadamard_in_channels(
                        attn.add_qkv_proj, dtype=dtypes[attn.add_k_proj_name], device=devices[attn.add_k_proj_name]
                    )
            if attn.out_proj_key in config.rotation.transforms or attn.add_out_proj_key in config.rotation.transforms:
                if (
                    attn.out_proj_key not in config.wgts.skips
                    or attn.out_proj_key not in config.ipts.skips
                    or attn.add_out_proj_key not in config.wgts.skips
                    or attn.add_out_proj_key not in config.ipts.skips
                ):
                    if head_rotation is None:
                        head_rotation = get_rotation_matrix(
                            attn.config.num_head_channels, random=config.rotation.random
                        )
                    if attn.v_proj is not None:
                        logger.debug(f"- Rotating {attn.v_proj_name} (out)")
                        rotate_out_channels(attn.v_proj.weight, rotation=head_rotation, bias=attn.v_proj.bias)
                    if attn.add_v_proj is not None:
                        logger.debug(f"- Rotating {attn.add_v_proj_name} (out)")
                        rotate_out_channels(attn.add_v_proj.weight, rotation=head_rotation, bias=attn.add_v_proj.bias)
                    if attn.o_proj is not None:
                        logger.debug(f"- Rotating {attn.o_proj_name} (in)")
                        rotate_in_channels(attn.o_proj.weight, rotation=head_rotation)
                    if attn.add_o_proj is not None:
                        logger.debug(f"- Rotating {attn.add_o_proj_name} (in)")
                        rotate_in_channels(attn.add_o_proj.weight, rotation=head_rotation)
            gc.collect()
            torch.cuda.empty_cache()
        ffn, add_ffn = transformer_block.ffn_struct, transformer_block.add_ffn_struct
        if ffn.up_proj_key in config.rotation.transforms:
            if ffn.up_proj_key not in config.wgts.skips or ffn.up_proj_key not in config.ipts.skips:
                logger.debug(f"- Hadamard transform on {ffn.up_proj_name} (in)")
                hadamard_in_channels(ffn.up_projs, dtype=dtypes[ffn.up_proj_name], device=devices[ffn.up_proj_name])
        if add_ffn is not None and add_ffn.up_proj_key in config.rotation.transforms:
            if add_ffn.up_proj_key not in config.wgts.skips or add_ffn.up_proj_key not in config.ipts.skips:
                logger.debug(f"- Hadamard transform on {add_ffn.up_proj_name} (in)")
                hadamard_in_channels(
                    add_ffn.up_projs, dtype=dtypes[add_ffn.up_proj_name], device=devices[add_ffn.up_proj_name]
                )
        if ffn.down_proj_key in config.rotation.transforms:
            if ffn.down_proj_key not in config.wgts.skips or ffn.down_proj_key not in config.ipts.skips:
                logger.debug(f"- Hadamard transform on {ffn.down_proj_name} (in)")
                hadamard_in_channels(
                    ffn.down_projs, dtype=dtypes[ffn.down_proj_name], device=devices[ffn.down_proj_name]
                )
        if add_ffn is not None and add_ffn.down_proj_key in config.rotation.transforms:
            if add_ffn.down_proj_key not in config.wgts.skips or add_ffn.down_proj_key not in config.ipts.skips:
                logger.debug(f"- Hadamard transform on {add_ffn.down_proj_name} (in)")
                hadamard_in_channels(
                    add_ffn.down_projs, dtype=dtypes[add_ffn.down_proj_name], device=devices[add_ffn.down_proj_name]
                )
        gc.collect()
        torch.cuda.empty_cache()
        tools.logging.Formatter.indent_dec()

    for n, m in linears.items():
        m.to(device=devices[n], dtype=dtypes[n])


# region block Hadamard rotation at the quantization boundary

RotationRecord = dict[str, tp.Any]
"""One rotated module: ``{"kind": "hadamard", "group_size": G, "signs": None | int8[G]}``.

The record is what was done, not what was asked: a rebuild regenerates ``M`` from it alone. No
matrix is stored -- ``G`` and an optional sign vector reproduce it bit for bit -- and the signs are
kept as a vector rather than a seed so that nothing at rebuild time depends on an RNG.
"""


def _draw_signs(config: DiffusionQuantConfig, module_name: str) -> torch.Tensor:
    """A ``{-1, +1}`` vector per module, from the configured seed and the module's name."""
    rotation = config.wgts.rotation
    generator = torch.Generator().manual_seed((rotation.seed * 0x9E3779B1 + zlib.crc32(module_name.encode())) & 0x7FFFFFFF)
    return (torch.randint(0, 2, (rotation.group_size,), generator=generator) * 2 - 1).to(torch.int8)


def _rotates(config: DiffusionQuantConfig, key: str) -> bool:
    """Whether a key is a rotation target: included, and quantized on at least one side."""
    if not config.wgts.rotation.is_enabled_for(key):
        return False
    quantized = (
        (config.enabled_wgts and config.wgts.is_enabled_for(key))
        or (config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(key))
        or (config.enabled_ipts and config.ipts.is_enabled_for(key))
    )
    return bool(quantized)


def plan_diffusion_weight_rotation(
    model: nn.Module | DiffusionModelStruct, config: DiffusionQuantConfig
) -> dict[str, RotationRecord]:
    """Decide which modules the block Hadamard rotation touches, and how. Reads no weights.

    A group of modules that read one input tensor is rotated whole or not at all: the cache a
    weight pass captures for the group is taken from one member's hook, so a member left
    unrotated would be calibrated on a rotated input it does not receive.

    Raises:
        ValueError: when an included key resolves to a module the rotation cannot fold -- not an
            ``nn.Linear``, or with ``in_features`` not a multiple of the group size -- or when a
            shared-input group is only partly included. Silence here would be a module left in the
            wrong basis with nothing raised, which is the failure this stage exists to rule out.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    if not (config.enabled_wgts and config.wgts.enabled_rotation):
        return {}
    rotation = config.wgts.rotation
    records: dict[str, RotationRecord] = {}
    for layer in model.block_structs:
        for group in unite_shared_inputs(iter_projection_groups(layer)):
            wanted = [_rotates(config, key) for key in group.member_keys]
            if not any(wanted):
                continue
            if not all(wanted):
                left_out = [name for name, w in zip(group.module_names, wanted, strict=True) if not w]
                raise ValueError(
                    f"quant.wgts.rotation includes only part of a group that reads one input tensor: "
                    f"{group.name} rotates but {', '.join(left_out)} would not. Include every member "
                    "key of the group or none."
                )
            for module_name, module in zip(group.module_names, group.modules, strict=True):
                if not isinstance(module, nn.Linear):
                    raise ValueError(
                        f"quant.wgts.rotation includes {module_name}, a {type(module).__name__}; the block "
                        "Hadamard rotation folds into nn.Linear only"
                    )
                if module.in_features % rotation.group_size != 0:
                    raise ValueError(
                        f"quant.wgts.rotation: {module_name} has in_features {module.in_features}, not a "
                        f"multiple of group_size {rotation.group_size}"
                    )
                records[module_name] = {
                    "kind": "hadamard",
                    "group_size": int(rotation.group_size),
                    "signs": _draw_signs(config, module_name) if rotation.random else None,
                }
    if not records:
        raise ValueError(
            "quant.wgts.rotation is enabled but no quantized module of this model carries any of its "
            f"included keys ({', '.join(rotation.includes)}); an enabled rotation that touches nothing "
            "would run every later pass in the wrong belief that it did"
        )
    return records


def find_block_hadamard_hook(module: nn.Module) -> BlockHadamardHook | None:
    """The block Hadamard hook registered on a module, if any."""
    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, BlockHadamardHook):
            return hook
    return None


def _install(module: nn.Module, module_name: str, record: RotationRecord, *, fold: bool) -> bool:
    """Put one module into the rotated basis. Returns whether anything was installed.

    Idempotent by inspection: a module already carrying a block Hadamard hook of the recorded
    width is left alone -- weight and hook -- which is what makes a second application in the same
    process (a resumed pass, a probe rebuilding through `ptq`) a no-op instead of a second fold.
    """
    if record.get("kind", "hadamard") != "hadamard":
        raise ValueError(f"unknown rotation kind {record.get('kind')!r} recorded for {module_name}")
    group_size = int(record["group_size"])
    existing = find_block_hadamard_hook(module)
    if existing is not None:
        if existing.group_size != group_size:
            raise RuntimeError(
                f"{module_name} already carries a block Hadamard rotation of width {existing.group_size}, "
                f"but the record says {group_size}"
            )
        return False
    matrix = block_hadamard_matrix(group_size, record.get("signs"), dtype=torch.float64, device=module.weight.device)
    if fold:
        fold_block_hadamard(module, matrix)
    hook_block_hadamard(module, matrix)
    settle_input_hook_order(module)
    return True


def _rotate(
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    records: dict[str, RotationRecord],
    *,
    fold: bool,
    desc: str,
) -> int:
    logger = tools.logging.getLogger(f"{__name__}.BlockRotate")
    residency = build_apply_residency(config) if fold else None
    remaining = dict(records)
    installed = 0
    for layer in tqdm(model.block_structs, desc=desc, leave=False, dynamic_ncols=True):
        targets = [
            (module_name, module)
            for _, module_name, module, _, _ in layer.named_key_modules()
            if module_name in remaining
        ]
        if not targets:
            continue
        held = residency.held(layer.module) if residency is not None else contextlib.nullcontext()
        with held:
            for module_name, module in targets:
                record = remaining.pop(module_name)
                if _install(module, module_name, record, fold=fold):
                    installed += 1
                    logger.debug("- %s %s (G=%d)", "Rotated" if fold else "Hooked", module_name, record["group_size"])
    if remaining:
        raise RuntimeError(
            f"the rotation record names {len(remaining)} module(s) this model does not have: "
            f"{', '.join(list(remaining)[:6])}{' and others' if len(remaining) > 6 else ''}. "
            "The record was written for a different model or structure."
        )
    return installed


@torch.inference_mode()
def rotate_diffusion_weights(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    records: dict[str, RotationRecord],
) -> None:
    """Fold ``W <- W M`` into every recorded module and register its input hook. The calibration half.

    Runs once, before any weight pass, under the same residency the apply loops use, so the fold
    is a per-block float64 round trip on the device rather than a model-wide copy. Weights the
    record does not name are not touched.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    if not records:
        return
    installed = _rotate(model, config, records, fold=True, desc="rotating weights")
    tools.logging.getLogger(f"{__name__}.BlockRotate").info(
        "- Block Hadamard rotation folded into %d of %d recorded module(s)", installed, len(records)
    )
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def apply_diffusion_rotation_runtime(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    records: dict[str, RotationRecord],
) -> None:
    """Install the input hook of every recorded module, leaving weights untouched. The rebuild half.

    A saved ``model.pt`` already holds ``W M``; only the ``x M`` half is missing. Rebuild = load
    the weight state dict + `apply_diffusion_smooth_runtime` + `apply_diffusion_branch_runtime` +
    this, in any order: the hook is placed after the smoothing hook and before the branch hook
    whatever order they arrive in.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    if not records:
        return
    _rotate(model, config, records, fold=False, desc="installing rotation hooks")


# endregion
