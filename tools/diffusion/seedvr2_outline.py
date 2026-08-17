# -*- coding: utf-8 -*-
"""Outline the SeedVR2 3B NaDiT for the graph viewer.

SeedVR2 has no pipeline builder yet — its checkpoint is a bare DiT state dict rather than a
diffusers pipeline — so the model is constructed here from ``configs_3b/main.yaml`` instead of
through ``DiffusionPtqRunConfig``. Everything after that is the ordinary path: the plugin supplies
the struct, and the struct supplies the quant keys, tiers and scale groups.

No checkpoint is loaded. Topology and shapes come from the architecture rather than the weights, so
the graph a randomly initialised NaDiT draws is the graph the real one draws.
"""

import argparse
import importlib.util
import os
import json
import sys
import types
import typing as tp

import torch

SEEDVR_ROOT = os.environ.get("SEEDVR2_ROOT", "./SeedVR")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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


def _struct_and_notes(model: torch.nn.Module, outline: tp.Any) -> tuple[tp.Any, tp.Any]:
    """Build the struct through the plugin, falling back to the module tree if it cannot.

    The fallback is what this tool ran on before the plugin existed, and it stays because a struct
    is the part most likely to break first on a model nobody has described yet: without one there
    are no quant keys, tiers or scale groups, but there is still a network graph to look at.
    """
    from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
    from deepcompressor.graph.annotate import quantization_facts

    try:
        struct = DiffusionModelStruct.construct(model)
    except Exception as error:  # noqa: BLE001 - any struct failure degrades to topology only
        print(f"note: no struct ({type(error).__name__}: {error}); drawing topology without quant metadata")
        names = block_families(model)
        return (
            types.SimpleNamespace(block_structs=[types.SimpleNamespace(name=name) for name in names]),
            outline.Annotations({}),
        )
    return struct, outline.Annotations(quantization_facts(struct))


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
    from deepcompressor.app.diffusion.models import import_plugin
    from deepcompressor.graph.probe import probe_module

    import_plugin("deepcompressor.app.diffusion.models.seedvr2")
    model = build_model(args.device)
    print(f"built NaDiT: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")
    trace = probe_module(model, **build_sample(args.device, args.frames, args.height, args.width, args.text))
    print(f"probed: {len(trace.modules)} module calls, {len(trace.operators)} operators")

    facts = outline.shape_table(trace)
    struct, notes = _struct_and_notes(model, outline)
    tree = outline.build_tree(model, "", facts, notes)
    families = sorted({block.name.rsplit(".", 1)[0] for block in struct.block_structs})
    print(f"block families: {families} ({len(struct.block_structs)} blocks)")

    # Nothing is patched, so the two stages are the same trace: the diff is empty, which is the truth.
    payload = outline.build_payload(model, struct, tree, tree, facts, facts, trace, trace)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(payload, file, separators=(",", ":"))
    print(f"wrote {args.output} ({len(payload['views'])} views)")

    if args.markdown:
        lines: list[str] = []
        outline.emit(model, struct, notes, facts, facts, lines, expand_all=False)
        with open(args.markdown, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
        print(f"wrote {args.markdown} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
