# -*- coding: utf-8 -*-
"""Compatibility exports and command-line entry point for Nunchaku conversion.

The engine converts any model from its declarative specification. These are the per-model
entry points that predate it, kept so that a script written against them keeps working; each
one names a specification and hands it straight over.
"""

import torch

from . import engine as _engine
from .engine import *  # noqa: F403
from .engine import (
    convert_to_nunchaku_model_state_dicts,
    convert_to_nunchaku_transformer_block_state_dict,
    main,
    update_state_dict,
)
from .specs import (
    BOOGU_EXPORT_SPEC,
    CURRENT_KEYS,
    FLUX1_EXPORT_SPEC,
    FLUX2_EXPORT_SPEC,
    LEGACY_KEYS,
    LOADER_RENAMED_KEYS,
    OutputPolicy,
    QWENIMAGE_EXPORT_SPEC,
    WAN2_EXPORT_SPEC,
)

_block_variant_maps = _engine._block_variant_maps
_get_block_variant = _engine._get_block_variant
_select_export_spec = _engine._select_export_spec


def _block_output_policy(nunchaku_flux2_smooth_key_compat: bool | None) -> OutputPolicy:
    """Read the tri-state these entry points took as the key naming it used to select."""
    if nunchaku_flux2_smooth_key_compat is None:
        return LEGACY_KEYS
    return LOADER_RENAMED_KEYS if nunchaku_flux2_smooth_key_compat else CURRENT_KEYS


def convert_to_nunchaku_flux_single_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    float_point: bool = False,
    nunchaku_flux2_smooth_key_compat: bool | None = None,
) -> dict[str, torch.Tensor]:
    variant = _get_block_variant(FLUX1_EXPORT_SPEC, "single")
    return convert_to_nunchaku_transformer_block_state_dict(
        state_dict=state_dict,
        scale_dict=scale_dict,
        smooth_dict=smooth_dict,
        branch_dict=branch_dict,
        block_name=block_name,
        **_block_variant_maps(variant, state_dict, block_name),
        float_point=float_point,
        output_policy=_block_output_policy(nunchaku_flux2_smooth_key_compat),
    )


def convert_to_nunchaku_flux_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    float_point: bool = False,
    nunchaku_flux2_smooth_key_compat: bool | None = None,
) -> dict[str, torch.Tensor]:
    variant = _get_block_variant(FLUX1_EXPORT_SPEC, "double")
    return convert_to_nunchaku_transformer_block_state_dict(
        state_dict=state_dict,
        scale_dict=scale_dict,
        smooth_dict=smooth_dict,
        branch_dict=branch_dict,
        block_name=block_name,
        **_block_variant_maps(variant, state_dict, block_name),
        float_point=float_point,
        output_policy=_block_output_policy(nunchaku_flux2_smooth_key_compat),
    )


def convert_to_nunchaku_flux2_klein_single_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    float_point: bool = False,
    nunchaku_flux2_smooth_key_compat: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Convert a FLUX.2 Klein single-stream block from its declared variant."""
    variant = _get_block_variant(FLUX2_EXPORT_SPEC, "klein_single")
    return convert_to_nunchaku_transformer_block_state_dict(
        state_dict=state_dict,
        scale_dict=scale_dict,
        smooth_dict=smooth_dict,
        branch_dict=branch_dict,
        block_name=block_name,
        **_block_variant_maps(variant, state_dict, block_name),
        float_point=float_point,
        output_policy=_block_output_policy(nunchaku_flux2_smooth_key_compat),
    )


def convert_to_nunchaku_flux2_klein_double_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    float_point: bool = False,
    nunchaku_flux2_smooth_key_compat: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Convert a FLUX.2 Klein double-stream block from its declared variant."""
    variant = _get_block_variant(FLUX2_EXPORT_SPEC, "klein_double")
    return convert_to_nunchaku_transformer_block_state_dict(
        state_dict=state_dict,
        scale_dict=scale_dict,
        smooth_dict=smooth_dict,
        branch_dict=branch_dict,
        block_name=block_name,
        **_block_variant_maps(variant, state_dict, block_name),
        float_point=float_point,
        output_policy=_block_output_policy(nunchaku_flux2_smooth_key_compat),
    )


def convert_to_nunchaku_qwenimage_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    float_point: bool = False,
) -> dict[str, torch.Tensor]:
    """Convert a QwenImage transformer block from its declared variant."""
    variant = _get_block_variant(QWENIMAGE_EXPORT_SPEC, "double")
    return convert_to_nunchaku_transformer_block_state_dict(
        state_dict=state_dict,
        scale_dict=scale_dict,
        smooth_dict=smooth_dict,
        branch_dict=branch_dict,
        block_name=block_name,
        **_block_variant_maps(variant, state_dict, block_name),
        float_point=float_point,
    )


def convert_to_nunchaku_wan2_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    float_point: bool = False,
) -> dict[str, torch.Tensor]:
    """Convert a Wan block from its declared variant."""
    variant = _get_block_variant(WAN2_EXPORT_SPEC, "double")
    converted = {
        local_name: state_dict[f"{block_name}.{local_name}"].clone().cpu()
        for local_name in variant.passthrough
        if f"{block_name}.{local_name}" in state_dict
    }
    update_state_dict(
        converted,
        convert_to_nunchaku_transformer_block_state_dict(
            state_dict=state_dict,
            scale_dict=scale_dict,
            smooth_dict=smooth_dict,
            branch_dict=branch_dict,
            block_name=block_name,
            **_block_variant_maps(variant, state_dict, block_name),
            float_point=float_point,
        ),
    )
    return converted


def convert_to_nunchaku_flux_state_dicts(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    float_point: bool = False,
    nunchaku_flux2_smooth_key_compat: bool | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    spec = FLUX1_EXPORT_SPEC if nunchaku_flux2_smooth_key_compat is None else FLUX2_EXPORT_SPEC
    return convert_to_nunchaku_model_state_dicts(
        spec,
        state_dict,
        scale_dict,
        smooth_dict,
        branch_dict,
        float_point=float_point,
        output_policy=spec.unrenamed_output_policy if nunchaku_flux2_smooth_key_compat is False else None,
    )


def convert_to_nunchaku_boogu_state_dicts(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    float_point: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return convert_to_nunchaku_model_state_dicts(
        BOOGU_EXPORT_SPEC, state_dict, scale_dict, smooth_dict, branch_dict, float_point=float_point
    )


def convert_to_nunchaku_qwenimage_state_dicts(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    float_point: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return convert_to_nunchaku_model_state_dicts(
        QWENIMAGE_EXPORT_SPEC, state_dict, scale_dict, smooth_dict, branch_dict, float_point=float_point
    )


def convert_to_nunchaku_wan2_state_dicts(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    float_point: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return convert_to_nunchaku_model_state_dicts(
        WAN2_EXPORT_SPEC, state_dict, scale_dict, smooth_dict, branch_dict, float_point=float_point
    )


if __name__ == "__main__":
    main()
