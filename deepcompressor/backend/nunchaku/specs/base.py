# -*- coding: utf-8 -*-
"""Declarative Nunchaku model export specifications."""

import enum
from dataclasses import dataclass, field

__all__ = [
    "BlockVariantSpec",
    "LayerSpec",
    "LinearOutputPolicy",
    "ModelExportSpec",
    "OutputPolicy",
]


class LinearOutputPolicy(enum.Enum):
    Flux1Legacy = "flux1-legacy"
    Flux2RenameCompat = "flux2-rename-compat"


@dataclass(frozen=True)
class OutputPolicy:
    linear: LinearOutputPolicy = LinearOutputPolicy.Flux1Legacy
    smooth_key: str = "smooth_factor"
    smooth_orig_key: str = "smooth_factor_orig"
    lora_down_key: str = "proj_down"
    lora_up_key: str = "proj_up"

    @classmethod
    def for_linear(cls, policy: LinearOutputPolicy) -> "OutputPolicy":
        if policy == LinearOutputPolicy.Flux2RenameCompat:
            return cls(linear=policy, smooth_key="smooth", smooth_orig_key="smooth_orig")
        return cls(linear=policy)


@dataclass(frozen=True)
class LayerSpec:
    output_name: str
    source_names: tuple[str, ...]
    converter: str = "linear"
    smooth_name: str = ""
    branch_name: str = ""


@dataclass(frozen=True)
class BlockVariantSpec:
    name: str
    path_pattern: str
    layers: tuple[LayerSpec, ...]


@dataclass(frozen=True)
class ModelExportSpec:
    name: str
    block_variants: tuple[BlockVariantSpec, ...]
    output_policy: OutputPolicy = field(default_factory=OutputPolicy)
    flat_modules: bool = False
