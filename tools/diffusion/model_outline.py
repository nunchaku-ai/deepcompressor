# -*- coding: utf-8 -*-
"""Outline a denoiser at the level the PTQ log names, one module per line, no operators.

Every module is listed, not just the quantizable ones, so a block reads as a whole: the norms and
attention that carry no weights are what explain why the projections are grouped the way they are.
A quantizable module additionally carries its scale group, and a group is the set of modules reading
one input tensor — the reason they are forced onto a single smoothing scale.
"""

import argparse
import json
import os
import re
import typing as tp
from collections import defaultdict

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.graph.annotate import merge_annotations, quantization_facts, transform_provenance
from deepcompressor.graph.probe import probe_module
from deepcompressor.graph.spec import GraphTrace, GraphTransformSpec


class ModuleFacts(tp.NamedTuple):
    inputs: list[str]
    outputs: list[str]
    module_type: str


def shape_table(trace: GraphTrace) -> dict[str, ModuleFacts]:
    """Map a module path to the shapes it read and wrote on its first call, plus its class."""
    tensors = {tensor.id: tensor for tensor in trace.tensors}

    def render(ids: tp.Sequence[str]) -> list[str]:
        shapes = []
        for tensor_id in ids:
            tensor = tensors.get(tensor_id)
            if tensor is not None:
                shapes.append("×".join(str(dim) for dim in tensor.shape) or "scalar")
        return shapes

    table: dict[str, ModuleFacts] = {}
    for call in trace.modules:
        if call.call_index == 0 and call.path:
            table[call.path] = ModuleFacts(
                render(call.inputs), render(call.outputs), call.module_type.rsplit(".", 1)[-1]
            )
    return table


def collapse(entries: tp.Iterable[tuple[str, str]]) -> dict[str, tuple[int, str, str]]:
    """Fold per-block repetitions into one row, since every block is transformed identically."""
    folded: dict[str, tuple[int, str, str]] = {}
    for name, detail in entries:
        pattern = re.sub(r"(?<=\.)\d+(?=\.|$)", "*", name)
        count, sample, _ = folded.get(pattern, (0, name, detail))
        folded[pattern] = (count + 1, sample, detail)
    return dict(sorted(folded.items()))


def describe(module: nn.Module) -> str:
    if isinstance(module, nn.Linear):
        return f"Linear {module.in_features}→{module.out_features}{'' if module.bias is not None else ' (no bias)'}"
    if isinstance(module, nn.Conv2d):
        return f"Conv2d {module.in_channels}→{module.out_channels} k{module.kernel_size[0]}"
    if isinstance(module, nn.Embedding):
        return f"Embedding {module.num_embeddings}×{module.embedding_dim}"
    return type(module).__name__


class Annotations:
    """What is known about a module beyond its shape: its quant key, its scale groups, its origin.

    The two group fields answer two different questions, and a reader needs both. ``group`` is the
    projection group, whose members are quantized as one weight and share a low-rank branch.
    ``input_group`` is everything reading the same input tensor, which is forced onto one input
    quantizer and one smoothing scale even across projection groups. The origin fields say which of
    those groups exist only because a transform put them there.
    """

    def __init__(self, facts: dict[str, dict[str, tp.Any]]) -> None:
        self.facts = facts

    def info(self, name: str, base: str = "") -> dict[str, tp.Any] | None:
        facts = self.facts.get(name)
        if not facts:
            return None

        def relative(value: str) -> str:
            return value[len(base) + 1 :] if base and value.startswith(f"{base}.") else value

        def members(field: str) -> list[str]:
            return [relative(item) for item in facts.get(field, ())]

        info = {
            "key": facts.get("quant_key", ""),
            "tier": facts.get("tier", ""),
            "techniques": list(facts.get("techniques", ())),
            "group": relative(facts["weight_group"]) if "weight_group" in facts else "",
            "group_members": members("weight_group_members"),
            "input_group": relative(facts["input_group"]) if "input_group" in facts else "",
            "input_members": members("input_group_members"),
            "transform": facts.get("transform", ""),
            "effect": facts.get("transform_effect", ""),
            "fused_from": members("fused_from"),
            "fused_into": relative(facts["fused_into"]) if "fused_into" in facts else "",
            "carved_from": relative(facts["carved_from"]) if "carved_from" in facts else "",
        }
        # An input group only says something when it holds more than the projection group already
        # drawn inside it; otherwise it is the same set of modules under a second name.
        if len(info["input_members"]) <= len(info["group_members"]):
            info["input_group"], info["input_members"] = "", []
        return info

    def render(self, name: str, base: str = "") -> str:
        info = self.info(name, base)
        if info is None:
            return ""
        parts = []
        if info["key"]:
            parts.append(f"key `{info['key']}`")
        if info["tier"]:
            parts.append(f"**{info['tier']}**")
        if info["fused_from"]:
            parts.append(f"fused from {', '.join(f'`{item}`' for item in info['fused_from'])}")
        if info["fused_into"]:
            parts.append(f"fused into `{info['fused_into']}`")
        if info["carved_from"]:
            parts.append(f"carved out of `{info['carved_from']}`")
        if len(info["group_members"]) > 1:
            parts.append(f"one weight scale over {len(info['group_members'])}")
        if info["input_members"]:
            parts.append(f"one smoothing scale over {len(info['input_members'])}: `{info['input_group']}`")
        return "  ·  " + " · ".join(parts) if parts else ""


def build_tree(
    module: nn.Module,
    path: str,
    facts: dict[str, ModuleFacts],
    notes: Annotations | None,
    base: str = "",
) -> dict[str, tp.Any]:
    """Turn a module subtree into plain data, one node per module and no operators."""
    entry = facts.get(path)
    return {
        "name": path.rsplit(".", 1)[-1] if path else "",
        "path": path,
        "type": type(module).__name__,
        "desc": describe(module),
        "inputs": list(entry.inputs) if entry else [],
        "outputs": list(entry.outputs) if entry else [],
        "called": entry is not None,
        "container": isinstance(module, (nn.ModuleList, nn.ModuleDict)),
        # Only Linear and Conv carry a weight, so they are the only modules quantization touches at
        # all. Everything else in a block — the norms, the activations, every operator — is there to
        # explain the wiring and is not a thing a scale can be attached to.
        "weighted": isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)),
        "quant": notes.info(path, base) if notes else None,
        "children": [
            build_tree(child, f"{path}.{name}" if path else name, facts, notes, base)
            for name, child in module.named_children()
        ],
    }


def find_subtree(tree: dict[str, tp.Any], path: str) -> dict[str, tp.Any] | None:
    if tree["path"] == path:
        return tree
    for child in tree["children"]:
        if path == child["path"] or path.startswith(f"{child['path']}."):
            return find_subtree(child, path)
    return None


def walk(
    module: nn.Module,
    path: str,
    depth: int,
    facts: dict[str, ModuleFacts],
    notes: Annotations,
    lines: list[str],
    base: str = "",
) -> None:
    for name, child in module.named_children():
        child_path = f"{path}.{name}" if path else name
        entry = facts.get(child_path)
        if entry is not None and (entry.inputs or entry.outputs):
            shape = f"  ·  {' , '.join(entry.inputs) or '—'} → {' , '.join(entry.outputs) or '—'}"
        elif isinstance(child, (nn.ModuleList, nn.ModuleDict)):
            # A plain container has no forward of its own; saying it was never called is noise.
            shape = ""
        elif entry is None:
            shape = "  ·  *not called*"
        else:
            shape = ""
        lines.append(f"{'  ' * depth}- `{name}` — {describe(child)}{shape}{notes.render(child_path, base)}")
        walk(child, child_path, depth + 1, facts, notes, lines, base)


def emit(
    model: nn.Module,
    struct: DiffusionModelStruct,
    notes: Annotations,
    before: dict[str, ModuleFacts],
    after: dict[str, ModuleFacts],
    lines: list[str],
    *,
    expand_all: bool,
) -> None:
    blocks = [block.name for block in struct.block_structs]
    families: dict[str, list[str]] = {}
    for name in blocks:
        families.setdefault(name.rsplit(".", 1)[0], []).append(name)

    lines.append(f"# {type(model).__name__}")
    lines.append("")
    for family, members in families.items():
        lines.append(f"- **{family}** — {len(members)} blocks")
    lines.append("")

    lines.append("## Outside the blocks")
    lines.append("")
    for name, child in model.named_children():
        if name in families:
            continue
        entry = after.get(name)
        shape = f"  ·  {' , '.join(entry.inputs)} → {' , '.join(entry.outputs)}" if entry else ""
        lines.append(f"- `{name}` — {describe(child)}{shape}{notes.render(name)}")
        walk(child, name, 1, after, notes, lines)
    lines.append("")

    shown: set[str] = set()
    for family, members in families.items():
        for block_name in members:
            block = dict(model.named_modules())[block_name]
            entry = after.get(block_name)
            if not expand_all and family in shown:
                lines.append(f"## {block_name} — identical in shape to `{members[0]}`")
                lines.append("")
                continue
            shown.add(family)
            lines.append(f"## {block_name} — {type(block).__name__}")
            lines.append("")
            if entry is not None:
                lines.append(f"in  {' , '.join(entry.inputs) or '—'}")
                lines.append(f"out {' , '.join(entry.outputs) or '—'}")
            lines.append("")
            walk(block, block_name, 0, after, notes, lines, block_name)
            lines.append("")

    retyped = sorted(
        (name, before[name].module_type, after[name].module_type)
        for name in set(before) & set(after)
        if before[name].module_type != after[name].module_type
    )
    removed = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    lines.append("## What the replace changed")
    lines.append("")
    lines.append(f"{len(retyped)} modules changed class, {len(removed)} paths disappeared, {len(added)} appeared.")
    lines.append("")
    lines.append("Every block of a family is transformed identically, so each row below stands for all of them.")
    lines.append("")
    for pattern, (count, sample, detail) in collapse(
        (name, f"{before[name].module_type} → **{after[name].module_type}**") for name, _, _ in retyped
    ).items():
        entry = after[sample]
        shapes = f"{' , '.join(entry.inputs) or '—'} → {' , '.join(entry.outputs) or '—'}"
        lines.append(f"- `{pattern}` ×{count} — {detail}  ·  {shapes}")
    for pattern, (count, sample, detail) in collapse((name, before[name].module_type) for name in removed).items():
        lines.append(f"- removed `{pattern}` ×{count} ({detail})")
    for pattern, (count, sample, detail) in collapse((name, after[name].module_type) for name in added).items():
        lines.append(f"- added `{pattern}` ×{count} ({detail})")


# Reshaping a tensor does not change what flows, so these are dissolved into the edge they sit on.
# Anything that combines or splits values stays, because a residual add or a concat is the topology.
_TRANSPARENT = {
    "view",
    "reshape",
    "transpose",
    "permute",
    "contiguous",
    "to",
    "_to_copy",
    "detach",
    "clone",
    "flatten",
    "unflatten",
    "squeeze",
    "unsqueeze",
    "expand",
    "expand_as",
    "type_as",
    "float",
    "alias",
    "as_tensor",
    "tensor",
    "requires_grad_",
    "size",
}

# At the structural level these go too. They pick apart or re-pack a tensor without mixing two
# sources, so dropping them leaves the wiring intact and takes the rotary-embedding arithmetic —
# which says nothing about how the block is put together — out of the picture.
_DETAIL_ONLY = {
    "__getitem__",
    "getitem",
    "select",
    "index_select",
    "unbind",
    "stack",
    "neg",
    "chunk",
    "split",
    "split_with_sizes",
    "cos",
    "sin",
    "sqrt",
    "rsqrt",
    "pow",
    "repeat_interleave",
}

_OP_LABELS = {"scaled_dot_product_attention": "attention"}


def op_name(op: str) -> str:
    """`torch._C._nn.scaled_dot_product_attention` reads better as `attention`."""
    head = op.rsplit(".", 1)[-1]
    return _OP_LABELS.get(head, head)


class _Aliases:
    """Union-find over tensor ids, so a chain of reshapes reads as a single edge."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, tensor_id: str) -> str:
        root = tensor_id
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(tensor_id, tensor_id) != root:
            tensor_id, self.parent[tensor_id] = self.parent[tensor_id], root
        return root

    def union(self, child: str, parent: str) -> None:
        self.parent[self.find(child)] = self.find(parent)


def build_flow(
    trace: GraphTrace,
    scope: str,
    leaves: tp.Mapping[str, dict[str, tp.Any]],
    *,
    detailed: bool = False,
) -> dict[str, tp.Any]:
    """Extract the module-level dataflow inside one scope: modules and joins as nodes, tensors as edges."""
    tensors = {tensor.id: tensor for tensor in trace.tensors}
    dissolved = _TRANSPARENT if detailed else _TRANSPARENT | _DETAIL_ONLY

    def inside(path: str) -> bool:
        return not scope or path == scope or path.startswith(f"{scope}.")

    def under_leaf(path: str) -> bool:
        return any(path == leaf or path.startswith(f"{leaf}.") for leaf in leaves)

    def dissolves(operator) -> bool:
        """Whether this call can be folded into the edge it sits on.

        Only a single-output operator may be. Folding away a `split` or a `chunk` would merge
        several different values into one, and the drawing would then show every consumer reading
        the whole tensor: a `SplitOutputLinear` concatenates its four parts and the block splits
        them straight back apart, so q, k, v and the feed-forward branch would appear to read one
        tensor in parallel rather than taking disjoint slices of it.
        """
        return op_name(operator.op) in dissolved and bool(operator.inputs) and len(operator.outputs) == 1

    scope_prefix = f"{scope}." if scope else ""

    aliases = _Aliases()
    for operator in trace.operators:
        if dissolves(operator):
            aliases.union(operator.outputs[0], operator.inputs[0])

    nodes: list[dict[str, tp.Any]] = []
    produced_by: dict[str, str] = {}
    consumed_by: dict[str, list[str]] = defaultdict(list)

    def add_node(node_id: str, label: str, kind: str, subtitle: str, ins, outs, extra=None) -> None:
        nodes.append({"id": node_id, "label": label, "kind": kind, "type": subtitle, **(extra or {})})
        for tensor_id in outs:
            produced_by.setdefault(aliases.find(tensor_id), node_id)
        for tensor_id in ins:
            consumed_by[aliases.find(tensor_id)].append(node_id)

    for call in trace.modules:
        if call.call_index or call.path not in leaves or not inside(call.path):
            continue
        leaf = leaves[call.path]
        add_node(
            call.path,
            call.path[len(scope) + 1 :] if scope else call.path,
            "module",
            leaf["desc"],
            call.inputs,
            call.outputs,
            {"quant": leaf.get("quant"), "weighted": bool(leaf.get("weighted"))},
        )

    for operator in trace.operators:
        label = op_name(operator.op)
        if dissolves(operator) or not inside(operator.scope) or under_leaf(operator.scope):
            continue
        if not operator.outputs:
            continue
        # The scope is the module the operator ran in, and without it every chain looks alike. A
        # boogu double-stream block runs six modulations side by side, each a `chunk` feeding an
        # `add`, a `tanh` and a `mul`; drawn as bare op names they are two dozen interchangeable
        # boxes. Named by scope, each one says which modulation it belongs to.
        op_scope = operator.scope
        if scope_prefix and op_scope.startswith(scope_prefix):
            op_scope = op_scope[len(scope_prefix) :]
        add_node(operator.id, label, "op", op_scope or label, operator.inputs, operator.outputs, {"scope": op_scope})

    # Whatever the scope reads without producing is a port into it, and likewise on the way out.
    boundary = next((call for call in trace.modules if call.path == scope and not call.call_index), None)
    if boundary is not None:
        for index, tensor_id in enumerate(boundary.inputs):
            root = aliases.find(tensor_id)
            if root not in produced_by and root in consumed_by:
                add_node(f"__in__{index}", f"in[{index}]", "input", "", (), (tensor_id,))
        for index, tensor_id in enumerate(boundary.outputs):
            root = aliases.find(tensor_id)
            if root in produced_by:
                add_node(f"__out__{index}", f"out[{index}]", "output", "", (tensor_id,), ())

    known = {node["id"] for node in nodes}
    edges = []
    for root, source in produced_by.items():
        tensor = tensors.get(root)
        for target in consumed_by.get(root, ()):
            if source != target and source in known and target in known:
                edges.append(
                    {
                        "from": source,
                        "to": target,
                        "shape": "×".join(str(dim) for dim in tensor.shape) if tensor else "",
                    }
                )
    # A tensor read twice by the same node yields the same edge twice; keep one.
    unique = {(edge["from"], edge["to"], edge["shape"]): edge for edge in edges}
    reachable = {node_id for edge in unique.values() for node_id in (edge["from"], edge["to"])}
    return {
        "nodes": [node for node in nodes if node["id"] in reachable],
        "edges": list(unique.values()),
    }


def fuse_scale_shift(flow: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """Draw a mul feeding one add as a single affine step.

    Both the modulation (`norm(x) * (1 + scale) + shift`) and the gated residual (`x + gate * y`)
    have this shape, and the graph alone cannot tell them apart, so the node is named after the
    arithmetic rather than after a role it may not have.
    """
    nodes = {node["id"]: dict(node) for node in flow["nodes"]}
    edges = [dict(edge) for edge in flow["edges"]]

    while True:
        consumers: dict[str, list[str]] = defaultdict(list)
        for edge in edges:
            consumers[edge["from"]].append(edge["to"])

        pair = None
        for node_id, node in nodes.items():
            if node["kind"] != "op" or node["label"] != "mul":
                continue
            targets = set(consumers[node_id])
            if len(targets) == 1:
                target = targets.pop()
                if nodes.get(target, {}).get("label") == "add":
                    pair = (node_id, target)
                    break
        if pair is None:
            break

        source, target = pair
        nodes[target]["label"] = "mul+add"
        nodes[target]["type"] = "mul+add"
        del nodes[source]
        rewired = {}
        for edge in edges:
            if edge["from"] == source and edge["to"] == target:
                continue
            if edge["to"] == source:
                edge = {**edge, "to": target}
            if edge["from"] == source:
                edge = {**edge, "from": target}
            if edge["from"] != edge["to"]:
                rewired[(edge["from"], edge["to"], edge["shape"])] = edge
        edges = list(rewired.values())

    return {"nodes": list(nodes.values()), "edges": edges}


def collapse_repeats(flow: dict[str, tp.Any], families: tp.Mapping[str, list[str]]) -> dict[str, tp.Any]:
    """Fold a run of identical blocks into one node, so the top view shows the trunk, not 25 copies."""
    folded: dict[str, str] = {}
    labels: dict[str, str] = {}
    for family, members in families.items():
        present = [name for name in members if any(node["id"] == name for node in flow["nodes"])]
        if len(present) < 2:
            continue
        head = present[0]
        labels[head] = f"{family} ×{len(present)}"
        for name in present[1:]:
            folded[name] = head

    if not folded:
        return flow

    nodes = [
        {**node, "label": labels.get(node["id"], node["label"])} for node in flow["nodes"] if node["id"] not in folded
    ]
    edges = {}
    for edge in flow["edges"]:
        source = folded.get(edge["from"], edge["from"])
        target = folded.get(edge["to"], edge["to"])
        if source != target:
            edges[(source, target, edge["shape"])] = {"from": source, "to": target, "shape": edge["shape"]}
    return {"nodes": nodes, "edges": list(edges.values())}


def leaf_index(tree: dict[str, tp.Any], into: dict[str, dict[str, tp.Any]]) -> dict[str, dict[str, tp.Any]]:
    """Collect the modules with no children of their own; those are the boxes worth drawing."""
    if not tree["children"]:
        into[tree["path"]] = tree
    else:
        for child in tree["children"]:
            leaf_index(child, into)
    return into


def build_payload(
    model: nn.Module,
    struct: DiffusionModelStruct,
    before_tree: dict[str, tp.Any],
    after_tree: dict[str, tp.Any],
    before: dict[str, ModuleFacts],
    after: dict[str, ModuleFacts],
    before_trace: GraphTrace,
    after_trace: GraphTrace,
) -> dict[str, tp.Any]:
    """Assemble what the viewer needs: one before/after subtree per block, plus the replace summary."""
    def split_block_name(name: str) -> tuple[str, int | None]:
        """``family.index`` for a stacked block; a UNet's ``mid_block`` is a family of one with no index."""
        family, _, index = name.rpartition(".")
        if family and index.isdigit():
            return family, int(index)
        return name, None

    families: dict[str, list[str]] = {}
    for block in struct.block_structs:
        families.setdefault(split_block_name(block.name)[0], []).append(block.name)

    views: list[dict[str, tp.Any]] = [{"id": "__outside__", "label": "Outside the blocks", "family": "", "index": None}]
    for family, members in families.items():
        for name in members:
            views.append({"id": name, "label": name, "family": family, "index": split_block_name(name)[1]})

    blocks = [block.name for members in families.values() for block in struct.block_structs if block.name in members]
    trees: dict[str, dict[str, tp.Any]] = {}
    flows: dict[str, dict[str, tp.Any]] = {}
    for view in views:
        outside = view["id"] == "__outside__"
        if outside:
            trees[view["id"]] = {
                stage: {**tree, "children": [c for c in tree["children"] if c["name"] not in families]}
                for stage, tree in (("before", before_tree), ("after", after_tree))
            }
        else:
            trees[view["id"]] = {
                "before": find_subtree(before_tree, view["id"]),
                "after": find_subtree(after_tree, view["id"]),
            }

        stage_flows = {}
        for stage, tree, trace in (("before", before_tree, before_trace), ("after", after_tree, after_trace)):
            subtree = trees[view["id"]][stage]
            if subtree is None:
                empty = {"nodes": [], "edges": []}
                stage_flows[stage] = {"structure": empty, "detailed": empty}
                continue
            leaves = leaf_index(subtree, {})
            if outside:
                # Each block is drawn whole here; its insides belong to that block's own view.
                for name in blocks:
                    node = find_subtree(tree, name)
                    if node is not None:
                        leaves[name] = node
            target = "" if outside else view["id"]
            built = {
                "structure": fuse_scale_shift(build_flow(trace, target, leaves)),
                "detailed": build_flow(trace, target, leaves, detailed=True),
            }
            if outside:
                built = {key: collapse_repeats(flow, families) for key, flow in built.items()}
            stage_flows[stage] = built
        flows[view["id"]] = stage_flows

    retyped = {
        name: (before[name].module_type, after[name].module_type)
        for name in set(before) & set(after)
        if before[name].module_type != after[name].module_type
    }
    changes = {
        "retyped": [{"path": name, "before": old, "after": new} for name, (old, new) in sorted(retyped.items())],
        "removed": sorted(set(before) - set(after)),
        "added": sorted(set(after) - set(before)),
    }
    return {
        "model": type(model).__name__,
        "families": [{"name": name, "count": len(members)} for name, members in families.items()],
        "views": views,
        "trees": trees,
        "flows": flows,
        "changes": changes,
    }


def load_tiny() -> tuple[nn.Module, tuple, dict, GraphTransformSpec | None, tp.Any]:
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    model = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=8,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(2, 2, 4),
    ).eval()
    kwargs = {
        "hidden_states": torch.randn(1, 16, 8),
        "encoder_hidden_states": torch.randn(1, 8, 16),
        "timestep": torch.tensor([0.5]),
        "img_ids": torch.zeros(16, 3),
        "txt_ids": torch.zeros(8, 3),
        "guidance": torch.tensor([4.0]),
        "return_dict": False,
    }
    return model, (), kwargs, None, None


def load_real(
    configs: list[str], device: str, spec_path: str | None, sample_path: str | None
) -> tuple[nn.Module, tuple, dict, GraphTransformSpec | None, tp.Any]:
    from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
    from deepcompressor.app.diffusion.models import model_plugin_registry

    config, _ = DiffusionPtqRunConfig.get_parser().parse_args(configs)
    name = config.pipeline.name
    # Most models have no spec yet, and those are exactly the ones worth looking at. Without one the
    # caller falls back to the plugin's own patch functions, which gives the shapes and the groups
    # but no provenance: there is nothing on disk that says which transform produced what. A spec
    # named explicitly on the command line still has to exist.
    default_spec = os.path.join("configs", "graph", f"{name}.graph.yaml")
    if spec_path is None and not os.path.isfile(default_spec):
        print(f"note: no graph spec at {default_spec}; patching with the plugin's own functions instead")
        spec = None
    else:
        spec = GraphTransformSpec.load(spec_path or default_spec)
    sample_path = sample_path or (spec.probe.get("sample") if spec else None) or config.quant.calib.get_sample_path()
    if not os.path.isfile(sample_path):
        raise FileNotFoundError(f"Calibration sample not found: {sample_path}")
    sample = torch.load(sample_path, map_location=device, weights_only=False)
    pipeline = config.pipeline.build(device=device, apply_patches=False)
    plugin = model_plugin_registry.maybe_get(name)
    model = (
        plugin.extract_model(pipeline)
        if plugin is not None
        else (pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer)
    )
    # The quant config comes back too: a model whose configuration writes its own `layers` rules —
    # boogu turns the modulation and the norms down to bf16 — gets different tiers from the built-in
    # role table, and reporting the built-in ones would make the outline disagree with the run.
    return (
        model,
        tuple(sample.get("input_args", ())),
        dict(sample.get("input_kwargs", {})),
        spec,
        config.quant,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Outline a denoiser at the level the PTQ log uses")
    parser.add_argument("configs", nargs="*", help="Diffusion YAML configs; omit to use a tiny stand-in model")
    parser.add_argument("--spec", help="Graph spec YAML; defaults to configs/graph/<model>.graph.yaml")
    parser.add_argument("--sample", help="Calibration .pt sample; defaults to the one named by the spec")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", help="Write markdown here instead of stdout")
    parser.add_argument("--json", help="Also write the viewer payload here")
    parser.add_argument("--expand-all", action="store_true", help="Expand every block, not just the first of each")
    args = parser.parse_args(argv)

    if args.configs:
        model, call_args, call_kwargs, spec, quant_config = load_real(args.configs, args.device, args.spec, args.sample)
    else:
        model, call_args, call_kwargs, spec, quant_config = load_tiny()

    before_trace = probe_module(model, *call_args, **call_kwargs)
    before = shape_table(before_trace)
    # The before tree carries provenance but no quant keys: the keys are resolved against the
    # transformed model, so a projection that the transform folds away has no scheme of its own.
    # What it does have is a destination, which is the whole reason to look at this side.
    provenance = transform_provenance(spec) if spec is not None else {}
    before_tree = build_tree(model, "", before, Annotations(provenance))
    if spec is not None:
        from deepcompressor.graph.transform import apply_graph_transforms, prune_graph_transform_sources

        try:
            spec.validate_trace(before_trace)
        except RuntimeError as error:
            # `apply_graph_transforms` resolves module paths and raises on its own if the spec no
            # longer fits, so a stale fingerprint is worth reporting but not worth stopping for.
            print(f"warning: {error}")
        apply_graph_transforms(model, spec)
    else:
        from deepcompressor.app.diffusion.nn.patch import (
            replace_fused_linear_with_concat_linear,
            replace_up_block_conv_with_concat_conv,
        )

        replace_fused_linear_with_concat_linear(model)
        replace_up_block_conv_with_concat_conv(model)
    after_trace = probe_module(model, *call_args, **call_kwargs)
    after = shape_table(after_trace)
    # The struct is built before the fused sources are pruned, exactly as `ptq()` does it: the
    # attention layout is resolved from `to_q`/`to_k`/`to_v`, which prune then removes.
    struct = DiffusionModelStruct.construct(model)
    if spec is not None:
        prune_graph_transform_sources(model, spec)

    notes = Annotations(merge_annotations(provenance, quantization_facts(struct, quant_config=quant_config)))
    if args.json:
        after_tree = build_tree(model, "", after, notes)
        payload = build_payload(model, struct, before_tree, after_tree, before, after, before_trace, after_trace)
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(payload, file, separators=(",", ":"))
        print(f"wrote {args.json} ({len(payload['views'])} views)")

    lines: list[str] = []
    emit(model, struct, notes, before, after, lines, expand_all=args.expand_all)
    text = "\n".join(lines) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(text)
        print(f"wrote {args.output} ({len(lines)} lines)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
