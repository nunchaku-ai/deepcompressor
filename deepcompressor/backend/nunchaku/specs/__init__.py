# -*- coding: utf-8 -*-

from .base import (
    CURRENT_KEYS,
    LEGACY_KEYS,
    LOADER_RENAMED_KEYS,
    BlockVariantSpec,
    LayerSpec,
    ModelExportSpec,
    OutputPolicy,
)
from .boogu import BOOGU_EXPORT_SPEC
from .flux import FLUX1_EXPORT_SPEC, FLUX2_EXPORT_SPEC
from .qwenimage import QWENIMAGE_EXPORT_SPEC
from .wan import WAN2_EXPORT_SPEC

__all__ = [
    "BOOGU_EXPORT_SPEC",
    "BlockVariantSpec",
    "CURRENT_KEYS",
    "EXPORT_SPECS",
    "FLUX1_EXPORT_SPEC",
    "FLUX2_EXPORT_SPEC",
    "LEGACY_KEYS",
    "LOADER_RENAMED_KEYS",
    "LayerSpec",
    "ModelExportSpec",
    "OutputPolicy",
    "QWENIMAGE_EXPORT_SPEC",
    "WAN2_EXPORT_SPEC",
]


EXPORT_SPECS: dict[str, ModelExportSpec] = {
    "boogu": BOOGU_EXPORT_SPEC,
    "qwenimage": QWENIMAGE_EXPORT_SPEC,
    "flux2": FLUX2_EXPORT_SPEC,
    "flux": FLUX1_EXPORT_SPEC,
    "wan2": WAN2_EXPORT_SPEC,
}
"""Every model that can be exported, in the order their names are matched against.

A checkpoint is routed here by its name, and the patterns overlap: a FLUX.2 checkpoint is
called flux2 or klein and so also answers to FLUX.1's ``*flux*``. The more specific model
therefore has to be offered first, which is why this is written out rather than collected.
"""
