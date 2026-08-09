# -*- coding: utf-8 -*-
"""Build a probe report from a stand-in model, to check the page rather than a quantization.

Probing a real checkpoint means loading a real model, which takes minutes and a GPU. Changing
the report's script does not, and the script is where the page's behaviour lives. This produces
a page with the same shape as a real one -- several checkpoints, several samples, real
measurements -- from a six-block transformer that builds in a second, so the page can be driven
and asserted on by `check_probe_page.mjs` after every change to it.

One of the settings deliberately leaves the feed-forward unquantized. That is the failure the
report exists to catch, and a check that never sees it fire is not checking anything.

    python -m tools.diffusion.make_probe_demo --output /tmp/probe-demo.html
    node tools/diffusion/check_probe_page.mjs /tmp/probe-demo.html
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.nn.probe import FakeQuantProbe
from deepcompressor.nn.probe_report import Combination, render_html
from deepcompressor.utils.hooks.branch import AccumBranchHook
from deepcompressor.utils.hooks.processor import ProcessHook


def _round_to_grid(tensor: torch.Tensor, bits: int, dim: int = -1) -> torch.Tensor:
    """Symmetric per-row quantization, which is all the report needs to have something to show."""
    limit = 2 ** (bits - 1)
    scale = tensor.abs().amax(dim=dim, keepdim=True).clamp_min(1e-8) / (limit - 1)
    return torch.round(tensor / scale).clamp(-limit, limit - 1) * scale


class _ActivationQuantizer:
    """A stand-in for a real quantizer, satisfying the processor protocol the hooks expect."""

    def __init__(self, bits: int, key: str = "x") -> None:
        self.bits, self.key, self.config = bits, key, None

    def is_enabled(self) -> bool:
        return True

    def get_input_packager(self):
        return None

    def get_output_packager(self):
        return None

    def process(self, tensor: torch.Tensor) -> torch.Tensor:
        return _round_to_grid(tensor, self.bits)


class _Block(nn.Module):
    """Attention-shaped and feed-forward-shaped projections, which is all that is being measured."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.proj(self.qkv(x).chunk(3, dim=-1)[0])
        return x + self.fc2(F.gelu(self.fc1(x)))


def _build(width: int, depth: int, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(*[_Block(width) for _ in range(depth)])


def _keyed(model: nn.Module) -> list[tuple[str, str, nn.Module]]:
    return [(name.rpartition(".")[2], name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear)]


def _originals(model: nn.Module) -> dict[str, torch.Tensor]:
    return {f"{n}.weight": m.weight.detach().clone() for n, m in model.named_modules() if isinstance(m, nn.Linear)}


def _quantize(model: nn.Module, *, weight_bits: int, act_bits: int, rank: int, skip_ffn: bool = False) -> None:
    """Fake-quantize the model the way the real pipeline does: replace the weight, attach hooks."""
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or (skip_ffn and "fc" in name):
            continue
        weight = module.weight.detach()
        quantized = _round_to_grid(weight, weight_bits)
        if rank:
            branch = LowRankBranch(module.in_features, module.out_features, rank, weight=weight - quantized)
            AccumBranchHook(branch).register(module)
        module.weight.data = quantized
        if act_bits:
            ProcessHook(_ActivationQuantizer(act_bits)).register(module)


SETTINGS: list[tuple[str, dict]] = [
    ("int4", {"weight_bits": 4, "act_bits": 8, "rank": 32}),
    ("int4 no branch", {"weight_bits": 4, "act_bits": 8, "rank": 0}),
    ("int8", {"weight_bits": 8, "act_bits": 8, "rank": 0}),
    ("int4 ffn skipped", {"weight_bits": 4, "act_bits": 8, "rank": 32, "skip_ffn": True}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="/tmp/probe-demo.html")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    samples = list(range(args.samples))
    combinations: list[Combination] = []
    for label, settings in SETTINGS:
        model = _build(args.width, args.depth)
        originals = _originals(model)
        _quantize(model, **settings)
        for index in samples:
            torch.manual_seed(100 + index)
            # A different scale per sample, so the combinations are not interchangeable and a
            # page that ignored the sample dropdown would be caught.
            batch = torch.randn(2, 48, args.width) * (1.0 + index)
            with FakeQuantProbe(_keyed(model), originals, bins=48) as probe:
                model(batch)
            combinations.append(Combination(label, str(index), probe.records))

    page = render_html(
        combinations,
        checkpoints=[{"id": label, "label": label} for label, _ in SETTINGS],
        samples=[
            {
                "id": str(index),
                "label": f"#{index} demo-{index:04d}.png @ step {index * 7}",
                "caption": f"demo-{index:04d}.png · step {index * 7}",
            }
            for index in samples
        ],
        metadata={
            "model": f"stand-in transformer ({args.depth} blocks, width {args.width})",
            "note": "a rendering check, not a quantization result",
        },
        detail=10,
    )
    with open(args.output, "w") as f:
        f.write(page)
    print(f"wrote {args.output} ({len(page) / 1024:.0f} KiB, {len(combinations)} combinations)")


if __name__ == "__main__":
    main()
