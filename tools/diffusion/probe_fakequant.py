# -*- coding: utf-8 -*-
"""Probe saved fake-quantized checkpoints and write one page you can browse.

Run after quantization, over whatever checkpoints you want to compare:

    python -m tools.diffusion.probe_fakequant \\
        examples/diffusion/configs/model/flux2-klein.yaml \\
        examples/diffusion/configs/svdquant/int4.yaml \\
        --checkpoint int4=runs/.../model \\
        --checkpoint w4a8=runs/.../model-w4a8 \\
        --sample 0 --sample 7 \\
        --output reports/klein-probe.html

Every checkpoint is measured on every sample and all of it goes into one page, so which
combination is on screen is a dropdown rather than a rerun. A second checkpoint can be put
beside the first to see which modules a setting actually moved.

A checkpoint is rebuilt from the full-precision model rather than patched over the last one.
Applying a second checkpoint on top of the first would compound its weights onto already
quantized ones and every number after that would be wrong, and the probe would have no way to
tell. Reloading is minutes; being quietly wrong is worse.
"""

import argparse
import base64
import gc
import io
import os
import sys
import time
import typing as tp

import torch

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.probe import probe_fake_quantization
from deepcompressor.app.diffusion.ptq import _place_denoiser, apply_configured_graph_transforms, ptq
from deepcompressor.nn.probe_report import Combination, render_html
from deepcompressor.utils import tools

THUMBNAIL = 192


def _parse_checkpoint(value: str) -> dict[str, str]:
    """``label=path``, or just a path whose directory name becomes the label."""
    label, _, path = value.partition("=")
    if not path:
        label, path = os.path.basename(os.path.dirname(value.rstrip("/"))) or value, value
    return {"id": label, "label": label, "path": path}


def _thumbnail(dirpath: str, filename: str) -> str:
    """The calibration image as a data URI, or nothing if it cannot be found.

    The report is a single file that gets copied off the machine that made it, so the image
    travels inside it or not at all.
    """
    root = os.path.join(dirpath, "samples")
    for extension in (".png", ".jpg", ".jpeg", ".webp"):
        path = os.path.join(root, f"{os.path.splitext(filename)[0]}{extension}")
        if not os.path.isfile(path):
            continue
        try:
            from PIL import Image

            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((THUMBNAIL, THUMBNAIL))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=78)
            return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        except Exception:  # noqa: BLE001 -- a missing thumbnail is not worth failing a report over
            return ""
    return ""


def _describe_samples(loader, dirpath: str, wanted: list[int]) -> list[dict[str, tp.Any]]:
    """Name the samples the probe will run, from the cache entries themselves."""
    described = []
    for index in wanted:
        entry = loader.dataset[index] if index < len(loader.dataset) else {}
        filename = str(entry.get("filename", index))
        step = entry.get("step", None)
        described.append(
            {
                "id": str(index),
                "label": f"#{index} {filename}" + (f" @ step {step}" if step is not None else ""),
                "caption": f"{filename}" + (f" · step {step}" if step is not None else ""),
                "thumb": _thumbnail(dirpath, filename),
            }
        )
    return described


def _build(config: DiffusionPtqRunConfig, device: torch.device) -> tuple[DiffusionModelStruct, tp.Any, list]:
    """A full-precision model, placed and graph-transformed exactly as a quantization run does."""
    plugin = model_plugin_registry.maybe_get(config.pipeline.name)
    offload = bool(getattr(config.quant.calib, "offload_layers", False))
    pipeline = config.pipeline.build(device="cpu" if offload else str(device), apply_patches=True)
    raw_model = plugin.extract_model(pipeline) if plugin is not None else pipeline
    residency, streamed = _place_denoiser(
        raw_model,
        plugin,
        model_name=config.pipeline.name,
        target_device=device,
        offload_layers=offload,
    )
    with residency.streaming(streamed):
        apply_configured_graph_transforms(raw_model, config, automatic=False, automatic_spec_path="")
    return DiffusionModelStruct.construct(raw_model), residency, streamed


def main() -> None:  # noqa: C901 -- a driver, and linear
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+", help="the same configs the quantization run was given")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=DIR")
    parser.add_argument("--sample", action="append", type=int, default=[], help="repeatable; defaults to 0")
    parser.add_argument("--output", default="reports/fakequant-probe.html")
    parser.add_argument("--bins", type=int, default=48)
    parser.add_argument("--detail", type=int, default=24, help="how many modules per combination carry histograms")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    logger = tools.logging.getLogger(__name__)
    tools.logging.setup(level=tools.logging.INFO)
    run_config, _ = DiffusionPtqRunConfig.get_parser().parse_args(args.configs)
    assert isinstance(run_config, DiffusionPtqRunConfig)
    run_config.skip_eval = run_config.skip_gen = True

    checkpoints = [_parse_checkpoint(value) for value in args.checkpoint] or [
        {"id": "as configured", "label": "as configured", "path": ""}
    ]
    samples = sorted(set(args.sample)) or [0]
    device = torch.device(args.device)
    combinations: list[Combination] = []
    described_samples: list[dict[str, tp.Any]] = []
    started = time.perf_counter()

    for checkpoint in checkpoints:
        logger.info(f"* Preparing {checkpoint['label']}")
        model, residency, streamed = _build(run_config, device)
        orig_weights: dict[str, torch.Tensor] = {}
        ptq(
            model,
            run_config.quant,
            cache=run_config.cache,
            load_dirpath=checkpoint["path"],
            save_dirpath="",
            probe_weights=orig_weights,
        )
        if not described_samples:
            loader = run_config.quant.calib.build_loader()
            described_samples = _describe_samples(loader, run_config.quant.calib.path, samples)
            del loader
        for index in samples:
            logger.info(f"* Probing {checkpoint['label']} on sample {index}")
            records = probe_fake_quantization(
                model,
                run_config.quant,
                orig_weights,
                sample=index,
                bins=args.bins,
                residency=residency,
                streamed_modules=streamed,
            )
            combinations.append(Combination(checkpoint["id"], str(index), records))
        del model, orig_weights
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    page = render_html(
        combinations,
        checkpoints=[{"id": c["id"], "label": c["label"], "path": c["path"]} for c in checkpoints],
        samples=described_samples,
        metadata={
            "model": run_config.pipeline.name,
            "calibration": run_config.quant.calib.path,
            "checkpoints": ", ".join(f"{c['label']} ({c['path'] or 'as configured'})" for c in checkpoints),
            "samples": ", ".join(str(index) for index in samples),
            "histogram bins": args.bins,
            "probed in": f"{time.perf_counter() - started:.0f}s",
        },
        detail=args.detail,
    )
    with open(args.output, "w") as f:
        f.write(page)
    logger.info(f"* Wrote {args.output} ({os.path.getsize(args.output) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    sys.exit(main())
