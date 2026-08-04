# -*- coding: utf-8 -*-
"""Boogu Nunchaku export policy."""

from .base import ModelExportSpec

BOOGU_EXPORT_SPEC = ModelExportSpec(
    name="boogu",
    block_variants=(),
    flat_modules=True,
    model_name_patterns=("*boogu*",),
)
