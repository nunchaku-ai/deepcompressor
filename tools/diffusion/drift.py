# -*- coding: utf-8 -*-
"""How far each block's real input is from the one it was calibrated on.

Blocks are calibrated in parallel: block N's cached input is block N-1's output computed with
N-1 *unquantized*, because the pipeline stores a layer's outputs before the yield that quantizes
it. At inference every predecessor is quantized, so the input a block actually receives has drifted
from the one its Hessian and its clipping range were chosen against.

This runs the model twice on the same sample -- once as quantized, once with every weight restored
and every quantizing hook silenced -- and reports, per block, how far apart the two inputs are.
That number is what a sequential calibration would be buying, and it costs one extra forward per
block to buy it.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig  # noqa: E402
from deepcompressor.app.diffusion.dataset.calib import DiffusionCalibCacheLoader  # noqa: E402
from deepcompressor.app.diffusion.ptq import prepare_denoiser, ptq  # noqa: E402
from deepcompressor.app.diffusion.dist import DistributedPtqContext  # noqa: E402
from deepcompressor.utils import tools  # noqa: E402
from deepcompressor.nn.probe import _describe_hook  # noqa: E402
from deepcompressor.utils.hooks.hook import Hook  # noqa: E402


def _restore(model, orig_weights) -> list:
    """Put the model back to full precision: original weights, every quantizing hook silenced."""
    silenced = []
    for module in model.modules():
        for registry in (module._forward_pre_hooks, module._forward_hooks):
            for hook in list(registry.values()):
                # Only what makes the arithmetic fake-quantized. A smoothing hook divides the
                # input by the same scale the weight was multiplied by, and the weights restored
                # below are the smoothed ones -- silencing it would leave the reference off by
                # that scale, which is the same mistake the probe made and had to be fixed.
                if isinstance(hook, Hook) and hook.activated and _describe_hook(hook, "pre").quantizing:
                    hook.deactivate()
                    silenced.append(hook)
    restored = 0
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        original = orig_weights.get(f"{name}.weight")
        if weight is not None and original is not None:
            weight.data = original.to(device=weight.device, dtype=weight.dtype)
            restored += 1
    return silenced, restored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--resume-dir", default="")
    parser.add_argument("--cache-root", default="")
    args, overrides = parser.parse_known_args()

    tools.logging.setup(level=tools.logging.INFO)
    logger = tools.logging.getLogger(__name__)
    extra = ["--cache-root", args.cache_root] if args.cache_root else []
    config, _ = DiffusionPtqRunConfig.get_parser().parse_args(args.configs + extra + overrides)
    config.skip_eval = config.skip_gen = True

    dist = DistributedPtqContext.create()
    prepared = prepare_denoiser(config, dist=dist)
    orig_weights: dict[str, torch.Tensor] = {}
    ptq(
        prepared.model,
        config.quant,
        cache=config.cache,
        load_dirpath="",
        resume_dirpath=args.resume_dir,
        save_dirpath="",
        cache_read_only=True,
        dist=dist,
        probe_weights=orig_weights,
    )
    model = prepared.model
    blocks = dict(model.get_named_layers(skip_pre_modules=True, skip_post_modules=True))
    logger.info(f"* Comparing the input of {len(blocks)} blocks")

    captured: dict[str, torch.Tensor] = {}

    def capture(name):
        def hook(module, inputs):
            tensor = next((a for a in inputs if torch.is_tensor(a)), None)
            if tensor is not None and name not in captured:
                captured[name] = tensor.detach().float().to("cpu")
            return None

        return hook

    loader = DiffusionCalibCacheLoader(config.quant.calib)
    sample = next(iter(loader.iter_samples()))
    device = next(model.module.parameters()).device
    forward = sample.to(device)

    runs = {}
    for label in ("quantized", "original"):
        captured.clear()
        handles = [getattr(block, "module", block).register_forward_pre_hook(capture(name)) for name, block in blocks.items()]
        with torch.inference_mode():
            model.module(*forward.args, **forward.kwargs)
        for handle in handles:
            handle.remove()
        runs[label] = dict(captured)
        if label == "quantized":
            _, restored = _restore(model.module, orig_weights)
            logger.info(f"* Restored {restored} weights and silenced the quantizing hooks")

    print(f"\n{'block':<44} {'drift':>9}")
    drifts = []
    for name in blocks:
        a, b = runs["quantized"].get(name), runs["original"].get(name)
        if a is None or b is None or a.shape != b.shape:
            continue
        drift = float((a - b).norm() / b.norm().clamp_min(1e-12))
        drifts.append((name, drift))
    for index, (name, drift) in enumerate(drifts):
        if index < 3 or index >= len(drifts) - 3 or index % max(len(drifts) // 8, 1) == 0:
            print(f"{name:<44} {drift * 100:8.3f}%")
    if drifts:
        values = [d for _, d in drifts]
        print(f"\nfirst block {values[0] * 100:.3f}%   last block {values[-1] * 100:.3f}%   "
              f"max {max(values) * 100:.3f}%")


if __name__ == "__main__":
    main()
