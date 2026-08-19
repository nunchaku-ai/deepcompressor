# -*- coding: utf-8 -*-
"""Declarative Nunchaku model export specifications."""

from dataclasses import dataclass, field

__all__ = [
    "BlockVariantSpec",
    "CURRENT_KEYS",
    "LEGACY_KEYS",
    "LOADER_RENAMED_KEYS",
    "LayerSpec",
    "ModelExportSpec",
    "OutputPolicy",
]


@dataclass(frozen=True)
class OutputPolicy:
    """The names a converted linear writes its smoothing factor and low-rank branch under.

    Nunchaku has renamed both over time and its loader rewrites some of the older names as it
    reads a checkpoint, so which names to emit is a fact about the reader a checkpoint is built
    for, not about the model it holds.
    """

    smooth_key: str = "smooth"
    smooth_orig_key: str = "smooth_orig"
    lora_down_key: str = "lora_down"
    lora_up_key: str = "lora_up"


LEGACY_KEYS = OutputPolicy()
"""The names Nunchaku's first checkpoints carry, which its loader still reads unchanged."""

LOADER_RENAMED_KEYS = OutputPolicy(lora_down_key="proj_down", lora_up_key="proj_up")
"""The branch under its current name, the smoothing factor left for the loader to rename."""

CURRENT_KEYS = OutputPolicy(
    smooth_key="smooth_factor",
    smooth_orig_key="smooth_factor_orig",
    lora_down_key="proj_down",
    lora_up_key="proj_up",
)
"""Every key under the name Nunchaku reads today, so its loader rewrites nothing."""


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
    match_all: tuple[str, ...] = ()
    passthrough: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelExportSpec:
    name: str
    block_variants: tuple[BlockVariantSpec, ...]
    output_policy: OutputPolicy = field(default_factory=OutputPolicy)
    unrenamed_output_policy: OutputPolicy | None = None
    """What to emit instead when the loader is not expected to rename anything on read.

    Only a model whose ``output_policy`` leans on that rename has an answer here; for the rest
    asking to opt out of a rename that is not happening is a mistake worth reporting.
    """
    flat_modules: bool = False
    model_name_patterns: tuple[str, ...] = ()
