# -*- coding: utf-8 -*-
"""Outline the SeedVR2 3B NaDiT: topology and shapes only.

There is no SeedVR2 model plugin on this branch — the support lives on
`origin/add-seedvr2-isr-quantization`, which predates the plugin refactor — so there is no
`DiffusionModelStruct` and therefore no quant keys, tiers or scale groups. The block families are
derived from the module tree instead, which is all the network graph needs.

No checkpoint is loaded. Topology and shapes come from the architecture, not the weights, so the
graph a randomly initialised NaDiT draws is the graph the real one draws.
"""

import argparse
import importlib.util
import json
import sys
import types

import torch

SEEDVR_ROOT = "/root/seedvr2-video-optimize/SeedVR"
REPO = "/root/deepcompressor"


def load_model_outline():
    spec = importlib.util.spec_from_file_location("model_outline", f"{REPO}/tools/diffusion/model_outline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_model(device: str) -> torch.nn.Module:
    from models.dit_v2.nadit import NaDiT

    # configs_3b/main.yaml, with its `${eval:...}` interpolations resolved by hand.
    dim, layers = 2560, 32
    return (
        NaDiT(
            vid_in_channels=33,
            vid_out_channels=16,
            vid_dim=dim,
            vid_out_norm="fusedrms",
            txt_in_dim=5120,
            txt_in_norm="fusedln",
            txt_dim=dim,
            emb_dim=6 * dim,
            heads=20,
            head_dim=128,
            expand_ratio=4,
            norm="fusedrms",
            norm_eps=1e-5,
            ada="single",
            qk_bias=False,
            qk_norm="fusedrms",
            patch_size=[1, 2, 2],
            num_layers=layers,
            mm_layers=10,
            mlp_type="swiglu",
            block_type=layers * ["mmdit_sr"],
            window=layers * [(4, 3, 3)],
            window_method=(layers // 2) * ["720pwin_by_size_bysize", "720pswin_by_size_bysize"],
            rope_type="mmrope3d",
            rope_dim=128,
        )
        .eval()
        .to(torch.bfloat16)
        .to(device)
    )


def build_sample(device: str, frames: int, height: int, width: int, text: int) -> dict:
    """One packed native-resolution sample: `na.flatten` gives (L, C) plus a (b, 3) shape."""
    return {
        "vid": torch.randn(frames * height * width, 33, dtype=torch.bfloat16, device=device),
        "txt": torch.randn(text, 5120, dtype=torch.bfloat16, device=device),
        "vid_shape": torch.tensor([[frames, height, width]], device=device),
        "txt_shape": torch.tensor([[text]], device=device),
        "timestep": torch.tensor([1.0], dtype=torch.bfloat16, device=device),
    }


def block_families(model: torch.nn.Module) -> list[str]:
    """The repeated-block names a struct would normally supply."""
    names = []
    for container, child in model.named_children():
        if isinstance(child, torch.nn.ModuleList) and len(child) > 1:
            names += [f"{container}.{index}" for index in range(len(child))]
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=f"{REPO}/tools/graph_viewer/data/seedvr2-slp25-3b.json")
    parser.add_argument("--markdown")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--text", type=int, default=16)
    args = parser.parse_args(argv)

    sys.path.insert(0, SEEDVR_ROOT)
    sys.path.insert(0, REPO)
    outline = load_model_outline()
    from deepcompressor.graph.probe import probe_module

    model = build_model(args.device)
    print(f"built NaDiT: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")
    trace = probe_module(model, **build_sample(args.device, args.frames, args.height, args.width, args.text))
    print(f"probed: {len(trace.modules)} module calls, {len(trace.operators)} operators")

    facts = outline.shape_table(trace)
    # No struct means no annotations at all; an empty mapping makes every `info()` return None.
    tree = outline.build_tree(model, "", facts, outline.Annotations({}))
    names = block_families(model)
    struct = types.SimpleNamespace(block_structs=[types.SimpleNamespace(name=name) for name in names])
    families = sorted({name.rsplit(".", 1)[0] for name in names})
    print(f"block families: {families} ({len(names)} blocks)")

    # Nothing is patched, so the two stages are the same trace: the diff is empty, which is the truth.
    payload = outline.build_payload(model, struct, tree, tree, facts, facts, trace, trace)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(payload, file, separators=(",", ":"))
    print(f"wrote {args.output} ({len(payload['views'])} views)")

    if args.markdown:
        lines: list[str] = []
        outline.emit(model, struct, outline.Annotations({}), facts, facts, lines, expand_all=False)
        with open(args.markdown, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
        print(f"wrote {args.markdown} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
