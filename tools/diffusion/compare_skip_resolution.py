# -*- coding: utf-8 -*-
"""Compare the skip lists `DiffusionQuantConfig.organize` resolves, before and after a change.

The role table in `quant/layers.py` and the legacy per-section `skips` lists both feed the same
concrete skip sets. Reworking how they combine is only safe if every shipped configuration comes
out with the same sets, which is what this prints.

The baseline reads its configurations from a git ref and combines them the old way (the role table
gated behind `layers or recipe`, unioning with the legacy lists when `layers` is absent). The
candidate reads the working tree and combines them the new way (role table always on, always
authoritative).

    python tools/diffusion/compare_skip_resolution.py --ref HEAD
"""

import argparse
import copy
import pathlib
import subprocess
import typing as tp

import yaml

from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.quant.layers import LayerQuantOverride, expand_layer_overrides

CONFIG_ROOT = pathlib.Path("examples/diffusion/configs")
# The files a model configuration is normally combined with. Later files win, matching how
# omniconfig merges them on the command line.
BASE_FILES = ("__default__.yaml", "svdquant/__default__.yaml", "svdquant/nvfp4.yaml", "svdquant/gptq.yaml")

# Where a skip list lives, and which decision field decides whether a key belongs in it.
SKIP_SECTIONS: tuple[tuple[str, str], ...] = (
    ("wgts", "wgts"),
    ("ipts", "ipts"),
    ("opts", "opts"),
    ("wgts.low_rank", "svd"),
    ("wgts.kernel_gptq", "gptq"),
    ("smooth.proj", "smooth"),
)


class Tree:
    """Reads configuration files either from the working tree or from a git ref."""

    def __init__(self, ref: str | None) -> None:
        self.ref = ref

    def read(self, path: pathlib.Path) -> dict:
        if self.ref is None:
            return yaml.safe_load(path.read_text()) or {}
        shown = subprocess.run(
            ["git", "show", f"{self.ref}:{path.as_posix()}"],
            capture_output=True,
            text=True,
        )
        return (yaml.safe_load(shown.stdout) or {}) if shown.returncode == 0 else {}

    def model_configs(self) -> list[pathlib.Path]:
        if self.ref is None:
            return sorted((CONFIG_ROOT / "model").glob("*.yaml"))
        listed = subprocess.run(
            ["git", "ls-tree", "--name-only", self.ref, f"{(CONFIG_ROOT / 'model').as_posix()}/"],
            capture_output=True,
            text=True,
            check=True,
        )
        return sorted(pathlib.Path(line) for line in listed.stdout.split() if line.endswith(".yaml"))


def deep_merge(base: dict, other: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_quant_config(tree: Tree, model_config: pathlib.Path) -> dict:
    merged: dict = {}
    for name in BASE_FILES:
        merged = deep_merge(merged, tree.read(CONFIG_ROOT / name))
    merged = deep_merge(merged, tree.read(model_config))
    return merged.get("quant") or {}


def read_at(quant: dict, dotted: str) -> dict:
    node: tp.Any = quant
    for part in dotted.split("."):
        node = (node or {}).get(part) or {}
    return node if isinstance(node, dict) else {}


def resolve(quant: dict, key_map: dict[str, set[str]], *, legacy: bool) -> dict[str, list[str]]:
    """Reproduce `organize`'s two stages under the old or the new combination rule."""
    layers = [LayerQuantOverride(**rule) for rule in (quant.get("layers") or [])]
    recipe = quant.get("recipe") or ""
    skips = {section: list(read_at(quant, section).get("skips") or []) for section, _ in SKIP_SECTIONS}

    if not legacy or layers or recipe:
        body_tier = "w4a16" if recipe == "w4a16-gptq" else "w4a4"
        decisions = expand_layer_overrides(key_map, layers, body_tier=body_tier)
        for section, field_name in SKIP_SECTIONS:
            resolved = {key for key, decision in decisions.items() if not getattr(decision, field_name)}
            if legacy and not layers:
                resolved |= set(skips[section])
            skips[section] = sorted(resolved)

    # Second stage: expand roles to concrete keys, then subtract what is already fully skipped.
    expanded = {
        section: {key for skip in skips[section] for key in key_map.get(skip, {skip})}
        for section, _ in SKIP_SECTIONS
    }
    for section in ("wgts.low_rank", "wgts.kernel_gptq"):
        expanded[section] -= expanded["wgts"]
    # Two lists are not read as written. Output quantization only consults its list when it is
    # enabled at all, and smoothing only reaches a key that some quantizer still covers, so a key
    # skipped by both weights and inputs is unsmoothable however the smoothing list reads.
    if not (read_at(quant, "opts").get("dtype") or quant.get("enable_opts")):
        expanded.pop("opts")
    expanded["smooth.proj"] |= expanded["wgts"] & expanded["ipts"]
    return {section: sorted(keys) for section, keys in expanded.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="git ref to read the baseline configurations from")
    args = parser.parse_args()

    key_map = DiffusionModelStruct._get_default_key_map()
    baseline, candidate = Tree(args.ref), Tree(None)
    baselines = {path.name: path for path in baseline.model_configs()}
    candidates = {path.name: path for path in candidate.model_configs()}

    exit_code = 0
    for name in sorted(baselines.keys() | candidates.keys()):
        if name not in baselines or name not in candidates:
            print(f"{'ADDED' if name not in baselines else 'REMOVED':>7}  {name}")
            exit_code = 1
            continue
        before = resolve(load_quant_config(baseline, baselines[name]), key_map, legacy=True)
        after = resolve(load_quant_config(candidate, candidates[name]), key_map, legacy=False)
        differences = {s: (before[s], after[s]) for s in before if before[s] != after[s]}
        print(f"{'same' if not differences else 'DIFFERS':>7}  {name}")
        for section, (old, new) in differences.items():
            exit_code = 1
            print(f"           {section}: -{sorted(set(old) - set(new))} +{sorted(set(new) - set(old))}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
