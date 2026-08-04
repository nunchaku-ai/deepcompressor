# -*- coding: utf-8 -*-
"""Compatibility exports and command-line entry point for Nunchaku conversion."""

from . import engine as _engine
from .engine import *  # noqa: F403
from .engine import main

_block_variant_maps = _engine._block_variant_maps
_detect_model_type = _engine._detect_model_type
_get_block_variant = _engine._get_block_variant


if __name__ == "__main__":
    main()
