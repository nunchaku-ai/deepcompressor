# -*- coding: utf-8 -*-
"""Render a captured GraphTrace as an ONNX graph that Netron can display.

The emitted files describe topology, not computation: no weight data is written and
``onnx.checker.check_model`` will reject them. They exist so that the model before and after
:mod:`deepcompressor.graph.transform` can be read side by side.
"""

import argparse
import json
import os
import re
import typing as tp
from collections import defaultdict

import onnx
from onnx import TensorProto, helper

from .annotate import merge_annotations, quantization_facts, transform_effect, transform_provenance
from .spec import GraphModuleCall, GraphOperatorCall, GraphTensor, GraphTrace

__all__ = ["block_scopes", "leaf_module_paths", "trace_to_onnx"]


_DTYPES: dict[str, int] = {
    "torch.float32": TensorProto.FLOAT,
    "torch.float": TensorProto.FLOAT,
    "torch.float64": TensorProto.DOUBLE,
    "torch.float16": TensorProto.FLOAT16,
    "torch.bfloat16": TensorProto.BFLOAT16,
    "torch.int64": TensorProto.INT64,
    "torch.long": TensorProto.INT64,
    "torch.int32": TensorProto.INT32,
    "torch.int16": TensorProto.INT16,
    "torch.int8": TensorProto.INT8,
    "torch.uint8": TensorProto.UINT8,
    "torch.bool": TensorProto.BOOL,
    "torch.complex64": TensorProto.COMPLEX64,
    "torch.complex128": TensorProto.COMPLEX128,
}

# Module classes and torch functions that have a standard ONNX spelling. Using it buys Netron's
# built-in colouring; the true Python class is kept in the `module_type` attribute. Anything absent
# keeps its own name, which is what makes a ConcatLinear or a ShiftedLinear stand out on sight.
_MODULE_OP_TYPES: dict[str, str] = {
    "Linear": "Gemm",
    "Conv1d": "Conv",
    "Conv2d": "Conv",
    "Conv3d": "Conv",
    "LayerNorm": "LayerNormalization",
    "RMSNorm": "RMSNormalization",
    "GroupNorm": "GroupNormalization",
    "Embedding": "Gather",
    "Dropout": "Dropout",
    "SiLU": "Sigmoid",
    "GELU": "Gelu",
    "ReLU": "Relu",
    "Softmax": "Softmax",
}

_FUNCTION_OP_TYPES: dict[str, str] = {
    "linear": "Gemm",
    "conv1d": "Conv",
    "conv2d": "Conv",
    "conv3d": "Conv",
    "layer_norm": "LayerNormalization",
    "rms_norm": "RMSNormalization",
    "group_norm": "GroupNormalization",
    "softmax": "Softmax",
    "cat": "Concat",
    "concat": "Concat",
    "stack": "Concat",
    "split": "Split",
    "chunk": "Split",
    "unbind": "Split",
    "split_with_sizes": "Split",
    "__getitem__": "Slice",
    "select": "Slice",
    "index_select": "Gather",
    "neg": "Neg",
    "add": "Add",
    "sub": "Sub",
    "mul": "Mul",
    "div": "Div",
    "matmul": "MatMul",
    "bmm": "MatMul",
    "reshape": "Reshape",
    "view": "Reshape",
    "unflatten": "Reshape",
    "permute": "Transpose",
    "transpose": "Transpose",
    "flatten": "Flatten",
    "squeeze": "Squeeze",
    "unsqueeze": "Unsqueeze",
    "expand": "Expand",
    "gelu": "Gelu",
    "silu": "Sigmoid",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "scaled_dot_product_attention": "Attention",
    "sin": "Sin",
    "cos": "Cos",
    "pow": "Pow",
    "sqrt": "Sqrt",
    "rsqrt": "Sqrt",
    "mean": "ReduceMean",
    "sum": "ReduceSum",
    "where": "Where",
    "pad": "Pad",
    "interpolate": "Resize",
}

# Calls that never reach a node: they neither change a tensor's shape nor its dtype. Everything else
# is kept, so a reshape or a dtype cast stays visible rather than silently rewriting an edge.
_PASSTHROUGH = frozenset(
    {
        "contiguous",
        "clone",
        "detach",
        "alias",
        "to",
        "type_as",
        "_to_copy",
        "lift_fresh",
        "requires_grad_",
        "float",
        "half",
        "bfloat16",
        "double",
        "cpu",
        "cuda",
    }
)


def _short_name(qualified: str) -> str:
    return qualified.rsplit(".", 1)[-1]


def leaf_module_paths(modules: tp.Sequence[GraphModuleCall]) -> set[str]:
    """Return the module paths that no other recorded module path extends.

    A container's computation is already drawn by its children, so only leaves become nodes.
    """
    paths = {call.path for call in modules if call.path}
    prefixes = set()
    for path in paths:
        parts = path.split(".")
        for index in range(1, len(parts)):
            prefixes.add(".".join(parts[:index]))
    return {path for path in paths if path not in prefixes}


_INDEXED = re.compile(r"^\d+$")


def block_scopes(modules: tp.Sequence[GraphModuleCall], *, minimum: int = 2) -> dict[str, list[int]]:
    """Group repeated `<container>.<index>` module paths into families, e.g. the transformer blocks.

    Only a top-level container counts. `transformer_blocks.0.attn.to_out.linears.1` belongs to the
    `transformer_blocks` family, and the nested `linears` list — which only exists because a
    transform created it — does not become a family of its own.
    """
    families: dict[str, set[int]] = defaultdict(set)
    for call in modules:
        prefix, _, index = call.path.partition(".")
        head = index.split(".", 1)[0]
        if prefix and _INDEXED.match(head):
            families[prefix].add(int(head))
    return {prefix: sorted(indices) for prefix, indices in families.items() if len(indices) >= minimum}


class _Aliases:
    """Union-find over tensor ids, so dropping a no-op does not break the edge it sat on."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, tensor_id: str) -> str:
        root = tensor_id
        while self._parent.get(root, root) != root:
            root = self._parent[root]
        while self._parent.get(tensor_id, tensor_id) != root:
            self._parent[tensor_id], tensor_id = root, self._parent[tensor_id]
        return root

    def union(self, source: str, target: str) -> None:
        self._parent[self.find(source)] = self.find(target)


def _is_passthrough(operator: GraphOperatorCall, tensors: dict[str, GraphTensor]) -> bool:
    if _short_name(operator.op) not in _PASSTHROUGH:
        return False
    if len(operator.inputs) != 1 or len(operator.outputs) != 1:
        return False
    source, target = tensors.get(operator.inputs[0]), tensors.get(operator.outputs[0])
    if source is None or target is None:
        return False
    return source.shape == target.shape and source.dtype == target.dtype


def _select(
    trace: GraphTrace,
) -> tuple[list[GraphModuleCall], list[GraphOperatorCall], _Aliases]:
    """Split the trace into the calls that become nodes and fold the rest into tensor aliases."""
    tensors = {tensor.id: tensor for tensor in trace.tensors}
    leaves = leaf_module_paths(trace.modules)
    aliases = _Aliases()
    operators: list[GraphOperatorCall] = []
    for operator in trace.operators:
        if not operator.outputs:
            continue
        if operator.scope in leaves:
            # Represented by that module's own node; its internals are not drawn.
            continue
        if _is_passthrough(operator, tensors):
            aliases.union(operator.outputs[0], operator.inputs[0])
            continue
        operators.append(operator)
    modules = [call for call in trace.modules if call.path in leaves]
    return modules, operators, aliases


def _in_scope(path: str, scope: str) -> bool:
    return not scope or path == scope or path.startswith(f"{scope}.")


def _tensor_type(tensor: GraphTensor) -> onnx.TypeProto:
    elem_type = _DTYPES.get(tensor.dtype, TensorProto.UNDEFINED)
    return helper.make_tensor_type_proto(elem_type, list(tensor.shape))


def _attribute_value(value: tp.Any) -> tp.Any:
    """Render an attribute so Netron shows it as a list of names rather than a Python repr.

    A group's members are the attribute a reader actually came for, and `"['a', 'b']"` is a poor
    way to show them; a list of strings becomes a STRINGS attribute, which is displayed one per row.
    """
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return str(value)


def trace_to_onnx(
    trace: GraphTrace,
    *,
    scope: str = "",
    annotations: tp.Mapping[str, tp.Mapping[str, tp.Any]] | None = None,
    input_names: tp.Mapping[str, str] | None = None,
    name: str = "graph",
) -> onnx.ModelProto:
    """Build an ONNX graph out of a trace, optionally restricted to one module subtree.

    ``annotations`` maps a module path to extra node attributes, which is how quantization metadata
    reaches the picture without this module depending on the diffusion app layer. ``input_names``
    maps a tensor id to a display name, so the model's own arguments are not shown as `tensor:3`.
    """
    tensors = {tensor.id: tensor for tensor in trace.tensors}
    modules, operators, aliases = _select(trace)
    annotations = annotations or {}

    entries: list[tuple[str, str, tuple[str, ...], tuple[str, ...], dict[str, tp.Any]]] = []
    for call in modules:
        if not _in_scope(call.path, scope):
            continue
        class_name = _short_name(call.module_type)
        attributes: dict[str, tp.Any] = {"module_type": call.module_type, "path": call.path}
        if call.call_index:
            attributes["call_index"] = call.call_index
        attributes.update(annotations.get(call.path, {}))
        node_name = call.path if not call.call_index else f"{call.path}#{call.call_index}"
        entries.append(
            (node_name, _MODULE_OP_TYPES.get(class_name, class_name), call.inputs, call.outputs, attributes)
        )
    for index, operator in enumerate(operators):
        if not _in_scope(operator.scope, scope):
            continue
        short = _short_name(operator.op)
        attributes = {"function": operator.op, **{k: v for k, v in operator.metadata.items() if v is not None}}
        node_name = f"{operator.scope}/{short}:{index}" if operator.scope else f"{short}:{index}"
        entries.append(
            (node_name, _FUNCTION_OP_TYPES.get(short, short), operator.inputs, operator.outputs, attributes)
        )

    # Resolve every edge through the alias table, then drop the self-loops an identity module makes.
    resolved: list[tuple[str, str, list[str], list[str], dict[str, tp.Any]]] = []
    producers: dict[str, str] = {}
    for node_name, op_type, inputs, outputs, attributes in entries:
        node_inputs = [aliases.find(tensor_id) for tensor_id in inputs]
        seen = set(node_inputs)
        node_outputs = [
            tensor_id for tensor_id in dict.fromkeys(aliases.find(item) for item in outputs) if tensor_id not in seen
        ]
        if not node_outputs:
            continue
        for tensor_id in node_outputs:
            producers.setdefault(tensor_id, node_name)
        resolved.append((node_name, op_type, node_inputs, node_outputs, attributes))

    # Name each edge after whatever produces it; `tensor:317` is unreadable in a viewer.
    counts: dict[str, int] = defaultdict(int)
    names: dict[str, str] = {}
    for tensor_id, node_name in producers.items():
        index = counts[node_name]
        counts[node_name] += 1
        names[tensor_id] = f"{node_name}/out:{index}" if index else f"{node_name}/out"
    for tensor_id, label in (input_names or {}).items():
        names.setdefault(aliases.find(tensor_id), label)

    nodes, consumed = [], set()
    for node_name, op_type, node_inputs, node_outputs, attributes in resolved:
        consumed.update(node_inputs)
        # An empty list has no attribute type to infer, so a technique list that came out empty is
        # dropped rather than left for `make_node` to choke on.
        rendered = {key: _attribute_value(value) for key, value in attributes.items()}
        nodes.append(
            helper.make_node(
                op_type,
                inputs=[names.get(tensor_id, tensor_id) for tensor_id in node_inputs],
                outputs=[names.get(tensor_id, tensor_id) for tensor_id in node_outputs],
                name=node_name,
                **{key: value for key, value in rendered.items() if value != []},
            )
        )

    inputs, outputs, values = [], [], []
    for tensor_id in dict.fromkeys(list(consumed) + list(producers)):
        tensor = tensors.get(tensor_id)
        if tensor is None:
            continue
        info = helper.make_value_info(names.get(tensor_id, tensor_id), _tensor_type(tensor))
        if tensor_id not in producers:
            inputs.append(info)
        elif tensor_id not in consumed:
            outputs.append(info)
        else:
            values.append(info)

    graph = helper.make_graph(nodes, name, inputs, outputs, value_info=values)
    model = helper.make_model(graph, producer_name="deepcompressor")
    model.doc_string = f"{trace.model_type} scope={scope or '<root>'}"
    return model


def _named_tensors(value: tp.Any, prefix: str = "") -> tp.Iterator[str]:
    """Walk a call's arguments in the same order the probe collects tensors, yielding a name each."""
    import dataclasses

    import torch

    if isinstance(value, torch.Tensor):
        yield prefix or "input"
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _named_tensors(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _named_tensors(item, f"{prefix}.{index}" if prefix else str(index))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _named_tensors(getattr(value, field.name), f"{prefix}.{field.name}")


def _root_input_names(trace: GraphTrace, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any]) -> dict[str, str]:
    root = next((call for call in trace.modules if not call.path), None)
    if root is None:
        return {}
    labels = [*_named_tensors(args, "arg"), *_named_tensors(kwargs)]
    return dict(zip(root.inputs, labels, strict=False))


def _write_views(
    trace: GraphTrace,
    stage: str,
    output_dir: str,
    *,
    input_names: tp.Mapping[str, str],
    annotations: tp.Mapping[str, tp.Mapping[str, tp.Any]] | None = None,
) -> dict[str, int]:
    """Write the whole graph plus one file per repeated block, returning each view's node count."""
    scopes = {"full": ""}
    for family, indices in block_scopes(trace.modules).items():
        for index in indices:
            scopes[f"{family}.{index}"] = f"{family}.{index}"
    counts = {}
    for view, scope in scopes.items():
        model = trace_to_onnx(
            trace, scope=scope, annotations=annotations, input_names=input_names, name=f"{view}.{stage}"
        )
        onnx.save(model, os.path.join(output_dir, f"{view}.{stage}.onnx"))
        counts[view] = len(model.graph.node)
    return counts


_BLOCK_INDEX = re.compile(r"(?<=\.)\d+(?=\.)")


def _fold(paths: tp.Iterable[str], notes: tp.Mapping[str, str]) -> list[str]:
    """Collapse the per-block repetitions of one path into a single row.

    Every block of a family is transformed identically, so listing all 20 copies of a path says
    nothing the first one did not already say.
    """
    families: dict[tuple[str, str], int] = defaultdict(int)
    for path in paths:
        # The note has to be folded along with the path. A note naming its block — "fused into
        # `transformer_blocks.0.attn.to_added_qkv`" — would otherwise keep one row per block, each
        # of them showing a `*` that claims to stand for all of them.
        families[(_BLOCK_INDEX.sub("*", path), _BLOCK_INDEX.sub("*", notes.get(path, "")))] += 1
    rows = []
    for (pattern, note), count in sorted(families.items()):
        suffix = f" ×{count}" if count > 1 else ""
        rows.append(f"- `{pattern}`{suffix}{f' — {note}' if note else ''}")
    return rows


def _write_diff(before: GraphTrace, after: GraphTrace, spec: tp.Any, path: str, *, stale: str = "") -> None:
    old, new = leaf_module_paths(before.modules), leaf_module_paths(after.modules)
    provenance = transform_provenance(spec)
    notes = {
        path_: " ".join(
            part
            for part in (
                f"`{fields['transform']}`" if "transform" in fields else "",
                f"into `{fields['fused_into']}`" if "fused_into" in fields else "",
                f"from {', '.join(f'`{name}`' for name in fields['fused_from'])}"
                if "fused_from" in fields
                else "",
                f"out of `{fields['carved_from']}`" if "carved_from" in fields else "",
                f"— {fields['transform_effect']}" if fields.get("transform_effect") else "",
            )
            if part
        )
        for path_, fields in provenance.items()
    }
    # A kind does not always do the same thing: `split_output` cuts some Linears in two and others
    # in four, and one row claiming either number for all of them would be wrong.
    kinds: dict[tuple[str, str], int] = defaultdict(int)
    for transform in spec.transforms:
        kinds[(transform.kind, transform_effect(transform))] += 1
    lines = [
        f"# Graph diff for {spec.model}",
        "",
        f"{len(spec.transforms)} transforms applied, {len(spec.skipped)} skipped.",
        f"Leaf modules: {len(old)} before, {len(new)} after.",
        "",
    ]
    if stale:
        lines += [
            "> **The spec no longer matches the probed graph.** Every transform below still resolved,",
            "> so the picture is drawn, but the spec was derived from a different model than this one:",
            "",
            f"> `{stale}`",
            "",
        ]
    lines += ["## Transforms by kind", ""]
    lines += [
        f"- `{kind}` ×{count} — {effect or 'see the spec'}" for (kind, effect), count in sorted(kinds.items())
    ]
    lines += ["", "## Removed", "", *_fold(old - new, notes)]
    lines += ["", "## Added", "", *_fold(new - old, notes)]
    lines += ["", "## Skipped transforms", ""]
    lines += [f"- `{', '.join(item.sources)}` — {item.kind}: {item.reason}" for item in spec.skipped]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export before/after denoiser graphs as ONNX for Netron")
    parser.add_argument("configs", nargs="+", help="Diffusion model and quantization YAML files")
    parser.add_argument("--spec", help="Graph spec YAML; defaults to configs/graph/<model>.graph.yaml")
    parser.add_argument("--sample", help="Calibration .pt sample; defaults to the one named by the spec")
    parser.add_argument("--output-dir", help="Defaults to configs/graph/<model>.views")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--strict", action="store_true", help="Fail on a stale spec fingerprint instead of noting it"
    )
    args = parser.parse_args(argv)

    import torch

    from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
    from deepcompressor.app.diffusion.models import model_plugin_registry
    from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct

    from .probe import probe_module
    from .spec import GraphTransformSpec
    from .transform import apply_graph_transforms, prune_graph_transform_sources

    config, _ = DiffusionPtqRunConfig.get_parser().parse_args(args.configs)
    name = config.pipeline.name
    spec_path = args.spec or os.path.join("configs", "graph", f"{name}.graph.yaml")
    spec = GraphTransformSpec.load(spec_path)
    sample_path = args.sample or spec.probe.get("sample") or config.quant.calib.get_sample_path()
    if not os.path.isfile(sample_path):
        raise FileNotFoundError(f"Calibration sample not found: {sample_path}")
    output_dir = args.output_dir or os.path.join("configs", "graph", f"{name}.views")
    os.makedirs(output_dir, exist_ok=True)

    sample = torch.load(sample_path, map_location=args.device, weights_only=False)
    input_args = tuple(sample.get("input_args", ()))
    input_kwargs = dict(sample.get("input_kwargs", {}))
    pipeline = config.pipeline.build(device=args.device, apply_patches=False)
    plugin = model_plugin_registry.maybe_get(name)
    model = (
        plugin.extract_model(pipeline)
        if plugin is not None
        else (pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer)
    )

    before = probe_module(model, *input_args, **input_kwargs)
    stale = ""
    try:
        spec.validate_trace(before)
    except RuntimeError as error:
        # The gate exists to stop a calibration run from applying a spec that was derived from a
        # different graph. This is a picture, and `apply_graph_transforms` raises on its own if a
        # path no longer resolves, so a stale fingerprint is stamped on the output instead of
        # refusing to draw anything. `--strict` restores the gate.
        if args.strict:
            raise
        stale = str(error)
        print(f"warning: {stale}")
    apply_graph_transforms(model, spec)
    # The struct is built between applying the transforms and pruning the fused sources, exactly as
    # `ptq()` does it: the attention layout is resolved from `to_q`/`to_k`/`to_v`, which prune then
    # removes. Building it after the prune would leave the attention structs unresolved.
    struct = DiffusionModelStruct.construct(model)
    prune_graph_transform_sources(model, spec)
    after = probe_module(model, *input_args, **input_kwargs)

    # The before graph gets provenance only: the quant keys are resolved against the transformed
    # model, so a projection that no longer exists has no scheme to report.
    provenance = transform_provenance(spec)
    annotations = {
        "before": provenance,
        "after": merge_annotations(provenance, quantization_facts(struct, quant_config=config.quant)),
    }

    manifest = {
        "model": name,
        "model_type": before.model_type,
        "spec": spec_path,
        "stale_spec": stale,
        "views": [],
    }
    stats = {
        stage: _write_views(
            trace,
            stage,
            output_dir,
            input_names=_root_input_names(trace, input_args, input_kwargs),
            annotations=annotations[stage],
        )
        for stage, trace in (("before", before), ("after", after))
    }
    families = block_scopes(after.modules)
    for view in stats["after"]:
        family, _, index = view.rpartition(".")
        manifest["views"].append(
            {
                "id": view,
                "family": family if family in families else "",
                "index": int(index) if family in families else None,
                "before": {"file": f"{view}.before.onnx", "nodes": stats["before"].get(view, 0)},
                "after": {"file": f"{view}.after.onnx", "nodes": stats["after"][view]},
            }
        )
    with open(os.path.join(output_dir, "index.json"), "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    _write_diff(before, after, spec, os.path.join(output_dir, "diff.md"), stale=stale)

    print(f"wrote {len(manifest['views'])} views to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
