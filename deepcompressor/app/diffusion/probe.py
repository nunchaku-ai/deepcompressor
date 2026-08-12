# -*- coding: utf-8 -*-
"""Running the fake-quantization probe over a quantized diffusion model.

This is the wiring: pick one calibration sample, run the denoiser on it once with the probe
installed, and write the report out beside the checkpoint. The measurement itself is in
`deepcompressor.nn.probe`, which knows nothing about diffusion.

Two things are specific to this path and worth saying here.

The sample is a real one. It comes from the same calibration cache the quantization was
calibrated on, so the activations the probe sees are the activations the quantizer was fitted
to -- not noise, which would exercise a range no real prompt reaches and make every layer look
either fine or ruined depending on the scale it was drawn at. One sample, at batch size one,
because the probe runs every module twice and holds a reference output for each.

The model may not be on the device. When the blocks are streamed, the probe's forward is a
whole-model forward -- the one kind of pass streaming is worst at -- so it is run inside the
same streaming context the graph transforms use, which brings each block over as it is called
and sends it back when it returns.
"""

import os
import typing as tp

import torch

from ...nn.probe import FakeQuantProbe, ModuleProbe
from ...nn.probe_report import Combination, render_html, render_json, summarize
from ...utils import tools
from .nn.struct import DiffusionModelStruct

__all__ = ["probe_fake_quantization", "write_probe_report"]


def probe_fake_quantization(
    model: DiffusionModelStruct,
    config: tp.Any,
    orig_weights: dict[str, torch.Tensor],
    *,
    sample: int = 0,
    bins: int = 64,
    dump_match: str = "",
    dump_dir: str = "",
    residency: tp.Any = None,
    streamed_modules: tp.Sequence[torch.nn.Module] = (),
) -> dict[str, ModuleProbe]:
    """Run the quantized denoiser on one calibration sample and measure what quantization did.

    Args:
        model (`DiffusionModelStruct`):
            The quantized model.
        config (`DiffusionQuantConfig`):
            The quantization configuration, read for its calibration cache.
        orig_weights (`dict[str, torch.Tensor]`):
            The weights as they were before quantization, keyed ``f"{name}.weight"``.
        sample (`int`, *optional*, defaults to `0`):
            Which calibration sample to run. Different samples exercise different ranges; the
            report says which one it used.
        bins (`int`, *optional*, defaults to `64`):
            How many bins each reported distribution is divided into.
        residency (`ModuleResidency` or `None`, *optional*, defaults to `None`):
            The block-streaming context, when the model is being kept on the host.
        streamed_modules (`Sequence[nn.Module]`, *optional*, defaults to `()`):
            The blocks to stream for the probe's forward pass.

    Returns:
        `dict[str, ModuleProbe]`:
            One record per key module, keyed by module name.
    """
    logger = tools.logging.getLogger(__name__)
    modules = [(key, name, module) for key, name, module, _parent, _field in model.named_key_modules()]
    logger.info(f"- Probing {len(modules)} modules on calibration sample {sample}")

    loader = config.calib.build_loader()
    loader.batch_size = 1
    forward_input = None
    for index, candidate in enumerate(loader.iter_samples()):
        if index == sample:
            forward_input = candidate
            break
    if forward_input is None:
        raise IndexError(f"calibration sample {sample} does not exist ({loader.num_samples} available)")

    device = next(model.module.parameters()).device
    if residency is not None and getattr(residency, "enabled", False):
        device = residency.device
    forward_input = forward_input.to(device)

    with torch.inference_mode():
        with FakeQuantProbe(
            modules, orig_weights, bins=bins, dump_match=dump_match, dump_dir=dump_dir
        ) as probe:
            if residency is not None and getattr(residency, "enabled", False):
                with residency.streaming(streamed_modules):
                    model.module(*forward_input.args, **forward_input.kwargs)
            else:
                model.module(*forward_input.args, **forward_input.kwargs)
    return probe.records


def write_probe_report(
    records: dict[str, ModuleProbe],
    dirpath: str,
    *,
    metadata: dict[str, tp.Any] | None = None,
    detail: int = 12,
) -> tuple[str, str]:
    """Write the probe's report as JSON and as one self-contained HTML page.

    This is the one-checkpoint, one-sample case. The page it writes has the same dropdowns as
    the comparison tool's, with one entry in each -- the same skeleton rather than a second one.

    Args:
        records (`dict[str, ModuleProbe]`):
            The probe's records.
        dirpath (`str`):
            The directory to write into, created if it does not exist.
        metadata (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
            Whatever identifies the run.
        detail (`int`, *optional*, defaults to `12`):
            How many of the worst modules get histograms.

    Returns:
        `tuple[str, str]`:
            The paths written, JSON first.
    """
    os.makedirs(dirpath, exist_ok=True)
    json_path = os.path.join(dirpath, "probe.json")
    html_path = os.path.join(dirpath, "probe.html")
    with open(json_path, "w") as f:
        f.write(render_json(records, metadata))
    with open(html_path, "w") as f:
        f.write(
            render_html(
                [Combination("this run", "0", records)],
                checkpoints=[{"id": "this run", "label": "this run"}],
                samples=[{"id": "0", "label": "the probed sample"}],
                metadata=metadata,
                detail=detail,
            )
        )
    logger = tools.logging.getLogger(__name__)
    summary = summarize(records)
    logger.info(f"- Probed {summary['num_modules']} modules, {summary['num_unhooked']} without a quantizing hook")
    if summary["output_rel_l2"]:
        quantiles = summary["output_rel_l2"]
        logger.info(
            f"- Local output error: median {quantiles['p50'] * 100:.3f}%, "
            f"p99 {quantiles['p99'] * 100:.3f}%, worst {quantiles['max'] * 100:.3f}%"
        )
    if summary["unhooked"]:
        logger.warning(f"- Not quantized: {', '.join(summary['unhooked'][:8])}")
    logger.info(f"- Wrote {html_path}")
    return json_path, html_path
