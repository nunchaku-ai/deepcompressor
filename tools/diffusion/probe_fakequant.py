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

Under torchrun the quantization itself is distributed, which is where the time goes and why it
is worth launching that way. The measurement is not distributed and does not need to be: every
rank holds a full replica and the probe has no collective in it, so every rank measures the same
thing. They all do, and only the main process writes -- leaving the other ranks idle instead would
park them in a collective for the next setting while the main one measures, which is how a run
dies on a watchdog timeout rather than on anything real.

A checkpoint is rebuilt from the full-precision model rather than patched over the last one.
Applying a second checkpoint on top of the first would compound its weights onto already
quantized ones and every number after that would be wrong, and the probe would have no way to
tell. Reloading is minutes; being quietly wrong is worse.
"""

import argparse
import base64
import gc
import io
import json
import os
import sys
import time
import typing as tp

import torch

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.dist import DistributedPtqContext
from deepcompressor.app.diffusion.probe import probe_fake_quantization
from deepcompressor.app.diffusion.ptq import prepare_denoiser, ptq
from deepcompressor.nn.probe_report import Combination, build_payload, render_payload, thin_payload
from deepcompressor.utils import tools

THUMBNAIL = 192


def _as_dirname(label: str) -> str:
    """A setting's label as a directory name, so two settings cannot share a checkpoint.

    They are different quantizations: a block finished under one says nothing about the same block
    under the other, and the fingerprint would refuse them anyway -- but refusing is a worse
    outcome than never colliding.
    """
    return "".join(character if character.isalnum() or character in "-_." else "-" for character in label)


def _parse_checkpoint(value: str) -> dict[str, str]:
    """``label=path``, or just a path whose parent directory names it.

    ``label=`` with nothing after it is a checkpoint quantized live from the configuration rather
    than loaded, which is how a setting with no saved checkpoint gets into the comparison. It is
    the presence of the separator that decides, not whether a path came with it -- splitting on
    emptiness would take ``int4=`` for a path named ``int4=``.
    """
    label, separator, path = value.partition("=")
    if not separator:
        label, path = os.path.basename(os.path.dirname(value.rstrip("/"))) or value, value
    return {"id": label, "label": label, "path": path}


def _parse_variant(value: str) -> dict[str, tp.Any]:
    """``label=extra.yaml[,extra2.yaml]`` -- a setting quantized live under extra configuration."""
    label, separator, configs = value.partition("=")
    if not separator:
        raise ValueError(f"--variant wants LABEL=CONFIG[,CONFIG], got {value!r}")
    return {"id": label, "label": label, "path": "", "configs": [c for c in configs.split(",") if c]}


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


def main() -> None:  # noqa: C901 -- a driver, and linear
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Optional rather than required because --redraw draws a page from numbers already on disk,
    # and asking for the model's configs to do that would be asking for something unused.
    parser.add_argument(
        "configs",
        nargs="*",
        help="the same configs the quantization run was given; not needed with --redraw",
    )
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=DIR")
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="LABEL=CFG[,CFG]",
        help="a labelled setting: the base configs plus these, quantized live. Repeatable, and "
        "the way to compare two quantization configurations rather than two saved checkpoints.",
    )
    parser.add_argument("--sample", action="append", type=int, default=[], help="repeatable; defaults to 0")
    parser.add_argument("--output", default="reports/fakequant-probe.html")
    parser.add_argument(
        "--redraw",
        nargs="+",
        default=[],
        metavar="MEASUREMENTS.json",
        help="draw the page from measurements a previous run wrote beside its report, and probe "
        "nothing. Every run writes that file; changing how the page looks is then a second's "
        "work rather than another quantization of the model. Several files are merged into one "
        "page -- how two checkpoints that need different configs, and so different probe runs, "
        "end up side by side.",
    )
    parser.add_argument(
        "--resume-dir",
        default="",
        help="keep each block as it is calibrated here, and pick up from it if the run is "
        "interrupted. Each setting gets its own subdirectory, because they are different "
        "quantizations and their finished blocks are not interchangeable.",
    )
    parser.add_argument("--bins", type=int, default=48)
    parser.add_argument("--detail", type=int, default=24, help="how many modules per combination carry histograms")
    parser.add_argument(
        "--dump-match",
        default="",
        metavar="REGEX",
        help="save the raw tensors of matching modules -- weight, branch, and the input as seen "
        "-- for offline what-if experiments",
    )
    parser.add_argument("--dump-dir", default="", help="where --dump-match keeps them, one file per module")
    parser.add_argument(
        "--detail-match",
        default="",
        metavar="REGEX",
        help="modules matching this always carry histograms, whatever their error ranks. What is "
        "worst and what an experiment is about are rarely the same modules.",
    )
    # Anything this parser does not recognise is handed to the configuration parser, so a run can
    # be pointed at a different setting the same way a quantization run is -- and, more to the
    # point, so it can be made to match a cache that was written under different settings.
    args, overrides = parser.parse_known_args()

    if not args.configs and not args.redraw:
        parser.error("configs are required unless --redraw is given")
    if args.redraw:
        # Before the model, the configs, and the distributed runtime, because none of them are
        # needed to draw a page from numbers that are already on disk.
        _write_page(merge_measurements([json.load(open(path)) for path in args.redraw]), args)
        return

    logger = tools.logging.getLogger(__name__)
    tools.logging.setup(level=tools.logging.INFO)
    def configure(extra: list[str]) -> DiffusionPtqRunConfig:
        parsed, _ = DiffusionPtqRunConfig.get_parser().parse_args(args.configs + extra + overrides)
        assert isinstance(parsed, DiffusionPtqRunConfig)
        parsed.skip_eval = parsed.skip_gen = True
        return parsed

    settings = [_parse_variant(value) for value in args.variant]
    settings += [{**_parse_checkpoint(value), "configs": []} for value in args.checkpoint]
    settings = settings or [{"id": "as configured", "label": "as configured", "path": "", "configs": []}]
    base_config = configure([])
    samples = sorted(set(args.sample)) or [0]
    dist = DistributedPtqContext.create()
    combinations: list[Combination] = []
    described_samples: list[dict[str, tp.Any]] = []
    started = time.perf_counter()

    for setting in settings:
        logger.info(f"* Preparing {setting['label']}")
        run_config = configure(setting["configs"])
        # Built by the same function the quantization run builds with, because the caches this
        # loads are keyed on the configuration rather than on the model: a model prepared even
        # slightly differently would read a cache written for a different set of modules.
        prepared = prepare_denoiser(run_config, dist=dist)
        orig_weights: dict[str, torch.Tensor] = {}
        ptq(
            prepared.model,
            run_config.quant,
            cache=run_config.cache,
            load_dirpath=setting["path"],
            resume_dirpath=(
                os.path.join(args.resume_dir, _as_dirname(setting["id"])) if args.resume_dir else ""
            ),
            save_dirpath="",
            # A diagnostic reads the cache and never writes it. Whatever a probe computes was
            # computed to be looked at once, under whatever overrides the command line carried,
            # and publishing that into the cache a quantization run will later read from would
            # be a poor trade for the seconds it saves.
            cache_read_only=True,
            dist=dist,
            probe_weights=orig_weights,
        )
        if not described_samples:
            loader = base_config.quant.calib.build_loader()
            described_samples = _describe_samples(loader, base_config.quant.calib.path, samples)
            del loader
        for index in samples:
            logger.info(f"* Probing {setting['label']} on sample {index}")
            records = probe_fake_quantization(
                prepared.model,
                run_config.quant,
                orig_weights,
                sample=index,
                bins=args.bins,
                dump_match=args.dump_match,
                dump_dir=os.path.join(args.dump_dir, _as_dirname(setting["id"])) if args.dump_dir else "",
                residency=prepared.residency,
                streamed_modules=prepared.streamed_blocks,
            )
            combinations.append(Combination(setting["id"], str(index), records))
        del prepared, orig_weights
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not dist.is_main_process:
        logger.info("* Measured on the main process; nothing to write here")
        return
    payload = build_payload(
        combinations,
        checkpoints=[{"id": s["id"], "label": s["label"], "path": s["path"]} for s in settings],
        samples=described_samples,
        metadata={
            "model": base_config.pipeline.name,
            "calibration": base_config.quant.calib.path,
            "settings": ", ".join(
                f"{s['label']} ({s['path'] or ', '.join(s['configs']) or 'as configured'})" for s in settings
            ),
            "samples": ", ".join(str(index) for index in samples),
            "histogram bins": args.bins,
            "probed in": f"{time.perf_counter() - started:.0f}s",
        },
    )
    _write_page(payload, args)


def merge_measurements(payloads: list[dict]) -> dict:
    """One payload out of several probe runs, so their checkpoints share a page.

    The dropdown lists every checkpoint in the order the files were given; ``pairs`` is keyed by
    checkpoint id and merged as such. Two files that name the same checkpoint id would overwrite
    each other silently, so that is refused; the samples have to be the same set for the
    comparison dropdown to line anything up, so a mismatch is refused as well.
    """
    if len(payloads) == 1:
        return payloads[0]
    merged = {"metadata": dict(payloads[0].get("metadata", {})), "checkpoints": [], "samples": [], "pairs": {}}
    seen: set[str] = set()
    for payload in payloads:
        for checkpoint in payload["checkpoints"]:
            if checkpoint["id"] in seen:
                raise ValueError(
                    f"checkpoint id {checkpoint['id']!r} appears in more than one measurements file; give each "
                    "probe run a distinct --checkpoint LABEL"
                )
            seen.add(checkpoint["id"])
            merged["checkpoints"].append(checkpoint)
        sample_ids = [sample["id"] for sample in payload["samples"]]
        if not merged["samples"]:
            merged["samples"] = list(payload["samples"])
        elif sample_ids != [sample["id"] for sample in merged["samples"]]:
            raise ValueError(
                f"the measurements files were probed on different samples ({sample_ids} vs "
                f"{[s['id'] for s in merged['samples']]}); a merged page needs the same samples in every file"
            )
        merged["pairs"].update(payload["pairs"])
    settings = [str(p.get("metadata", {}).get("settings", "")) for p in payloads]
    merged["metadata"]["settings"] = "; ".join(s for s in settings if s)
    merged["metadata"]["probed in"] = " + ".join(str(p.get("metadata", {}).get("probed in", "?")) for p in payloads)
    return merged


def _write_page(payload: dict, args: argparse.Namespace) -> None:
    """Write the page, and beside it everything the page was drawn from.

    The measurements are kept whole -- every histogram, for every module -- while the page carries
    only the ones it draws. That is the point of writing both: what the page should show is a
    question that gets asked several times, and it should not cost a run of the model each time.
    """
    logger = tools.logging.getLogger(__name__)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    measurements = os.path.splitext(args.output)[0] + ".measurements.json"
    with open(measurements, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    with open(args.output, "w") as f:
        f.write(render_payload(thin_payload(payload, detail=args.detail, detail_match=args.detail_match)))
    logger.info(f"* Wrote {args.output} ({os.path.getsize(args.output) / 2**20:.1f} MiB)")
    logger.info(
        f"* Kept the measurements in {measurements} "
        f"({os.path.getsize(measurements) / 2**20:.1f} MiB); redraw with --redraw {measurements}"
    )


if __name__ == "__main__":
    sys.exit(main())
