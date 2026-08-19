# -*- coding: utf-8 -*-
"""Expand the compact model/format/recipe/preset CLI into config files."""

import argparse
import os

__all__ = ["expand_selector_args"]


_CONFIG_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "diffusion", "configs")
)


def expand_selector_args(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model")
    parser.add_argument("--format", choices=("int4", "nvfp4"))
    parser.add_argument(
        "--recipe",
        choices=("w4a4-svd-gptq", "w4a4-gptq", "w4a16-gptq", "bf16"),
    )
    parser.add_argument("--preset", choices=("accurate", "fast"))
    selectors, remaining = parser.parse_known_args(argv)
    if not any((selectors.model, selectors.format, selectors.recipe, selectors.preset)):
        return argv
    missing = [
        name
        for name in ("model", "format", "recipe", "preset")
        if getattr(selectors, name) is None
    ]
    if missing:
        raise ValueError(f"Compact diffusion CLI requires all selectors; missing: {', '.join(missing)}")
    config_paths = [
        os.path.join(_CONFIG_ROOT, "model", f"{selectors.model}.yaml"),
        os.path.join(_CONFIG_ROOT, "svdquant", f"{selectors.format}.yaml"),
    ]
    if selectors.recipe != "bf16":
        config_paths.append(os.path.join(_CONFIG_ROOT, "svdquant", "gptq.yaml"))
    config_paths.extend(
        (
            os.path.join(_CONFIG_ROOT, "recipe", f"{selectors.recipe}.yaml"),
            os.path.join(_CONFIG_ROOT, "preset", f"{selectors.preset}.yaml"),
        )
    )
    missing_paths = [path for path in config_paths if not os.path.isfile(path)]
    if missing_paths:
        raise FileNotFoundError(f"Selector config not found: {missing_paths[0]}")
    return [*config_paths, *remaining]
