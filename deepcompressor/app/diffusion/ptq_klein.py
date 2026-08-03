# -*- coding: utf-8 -*-
"""Compatibility import for the unified diffusion PTQ entry point."""

import sys

from deepcompressor.utils import tools

from .config import DiffusionPtqRunConfig
from .ptq import main
from .selectors import expand_selector_args

__all__ = ["main"]


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    config, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(
        expand_selector_args(sys.argv[1:])
    )
    if unused_cfgs or unused_args is not None or unknown_args:
        raise ValueError(
            f"Invalid config: unused={unused_cfgs}, args={unused_args}, unknown={unknown_args}"
        )
    main(config, logging_level=tools.logging.DEBUG)
