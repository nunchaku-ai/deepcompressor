# -*- coding: utf-8 -*-
"""Dump zero-GPU diffusion refactor baselines from the checked-out source tree."""

import argparse
import ast
import dataclasses
import json
import os
import tempfile
from pathlib import Path


def _skip_snapshot(quant) -> dict[str, list[str]]:
    return {
        "wgts": list(quant.wgts.skips) if quant.wgts else [],
        "wgts_calib_range": list(quant.wgts.calib_range.skips) if quant.wgts and quant.wgts.calib_range else [],
        "gptq": list(quant.wgts.kernel_gptq.skips) if quant.wgts and quant.wgts.kernel_gptq else [],
        "low_rank": list(quant.wgts.low_rank.skips) if quant.wgts and quant.wgts.low_rank else [],
        "ipts": list(quant.ipts.skips) if quant.ipts else [],
        "ipts_calib_range": list(quant.ipts.calib_range.skips) if quant.ipts and quant.ipts.calib_range else [],
        "opts": list(quant.opts.skips) if quant.opts else [],
        "opts_calib_range": list(quant.opts.calib_range.skips) if quant.opts and quant.opts.calib_range else [],
        "smooth": list(quant.smooth.proj.skips) if quant.smooth and quant.smooth.proj else [],
        "extra_wgts": list(quant.extra_wgts.includes) if quant.extra_wgts else [],
    }


def _patch_functions(repo_root: Path) -> list[dict[str, object]]:
    path = repo_root / "deepcompressor/app/diffusion/nn/patch.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=os.fspath(path))
    prefixes = ("replace_", "shift_")
    return [
        {"name": node.name, "line": node.lineno, "doc": ast.get_docstring(node) or ""}
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(prefixes)
    ]


def _boundary_declarations() -> dict[str, dict[str, str]]:
    from deepcompressor.app.diffusion.nn import struct as structs

    fields = (
        "input_embed_rkey",
        "time_embed_rkey",
        "add_time_embed_rkey",
        "text_embed_rkey",
        "text_norm_rkey",
        "norm_in_rkey",
        "proj_in_rkey",
        "norm_out_rkey",
        "proj_out_rkey",
    )
    from deepcompressor.app.diffusion.models import model_plugin_registry

    candidates = {}
    for name in ("UNetStruct", "DiTStruct", "DualBlockDiTStruct"):
        struct = getattr(structs, name, None)
        if struct is not None:
            candidates[name] = struct
    for plugin in model_plugin_registry.plugins:
        for struct in plugin.struct_classes():
            candidates.setdefault(struct.__name__, struct)
    return {
        name: {field: getattr(struct, field) for field in fields if hasattr(struct, field)}
        for name, struct in candidates.items()
    }


def _atomic_json_dump(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Git revision represented by the working tree")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
    from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct

    repo_root = Path.cwd()
    model_names = ("flux.1-dev", "qwenimage", "flux2-klein", "boogu-image-edit-turbo")
    snapshots = {}
    config_parser = DiffusionPtqRunConfig.get_parser()
    for model_name in model_names:
        for quant_format in ("int4", "nvfp4"):
            parsed, _, unused_configs, unused_args, unknown_args = config_parser.parse_known_args(
                [
                    f"examples/diffusion/configs/model/{model_name}.yaml",
                    f"examples/diffusion/configs/svdquant/{quant_format}.yaml",
                    "examples/diffusion/configs/svdquant/gptq.yaml",
                ]
            )
            config = parsed[""] if isinstance(parsed, dict) else parsed
            snapshots[f"{model_name}/{quant_format}"] = {
                "skips": _skip_snapshot(config.quant),
                "default_dirname": config.quant.generate_default_dirname(),
                "cache_paths": dataclasses.asdict(config.cache.path),
                "unused_configs": unused_configs,
                "unused_args": unused_args,
                "unknown_args": unknown_args,
            }

    key_map = {
        key: sorted(values) for key, values in sorted(DiffusionModelStruct._get_default_key_map().items())
    }
    ignore_lines = [
        line
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if any(token in line for token in ("datasets", "outputs", "cache"))
    ]
    payload = {
        "revision": args.revision,
        "patch_functions": _patch_functions(repo_root),
        "config_snapshots": snapshots,
        "key_map": key_map,
        "boundary_declarations": _boundary_declarations(),
        "gitignore_relevant": ignore_lines,
    }
    _atomic_json_dump(payload, Path(args.output))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
