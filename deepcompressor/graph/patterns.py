# -*- coding: utf-8 -*-
"""Pattern discovery for quantization-oriented graph transformations."""

import typing as tp
from collections import Counter, defaultdict

import torch.nn as nn

from deepcompressor.nn.struct.attn import FeedForwardConfigStruct

from .spec import GraphModuleCall, GraphTrace, GraphTransform, GraphTransformSpec, SkippedTransform

__all__ = ["discover_graph_transforms"]


def _get_child(owner: tp.Any, name: str) -> tp.Any:
    if isinstance(owner, (list, tuple, nn.ModuleList)) and name.isdigit():
        return owner[int(name)]
    if isinstance(owner, dict):
        return owner[name]
    return getattr(owner, name)


def _resolve(root: tp.Any, path: str) -> tp.Any:
    value = root
    for name in filter(None, path.split(".")):
        value = _get_child(value, name)
    return value


def _common_parent(paths: tp.Sequence[str]) -> str:
    split_paths = [path.split(".") for path in paths]
    common = []
    for parts in zip(*split_paths, strict=False):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return ".".join(common[:-1] if len(common) == min(map(len, split_paths)) else common)


def _fused_qkv_target(paths: tp.Sequence[str]) -> str:
    parent = paths[0].rsplit(".", 1)[0] if "." in paths[0] else ""
    names = [path.rsplit(".", 1)[-1] for path in paths]
    replacements = (
        ("to_q", "to_qkv"),
        ("q_proj", "qkv_proj"),
        ("_q", "_qkv"),
        ("q", "qkv"),
    )
    for suffix, target in replacements:
        if names[0].endswith(suffix):
            prefix = names[0][: -len(suffix)]
            return f"{parent}.{prefix}{target}" if parent else f"{prefix}{target}"
    return f"{parent}.fused_qkv" if parent else "fused_qkv"


def _is_qkv_group(paths: tp.Sequence[str]) -> bool:
    names = [path.rsplit(".", 1)[-1].lower() for path in paths]
    joined = " ".join(names)
    return len(paths) in (2, 3) and all(token in joined for token in ("q", "k")) and (
        len(paths) == 2 or "v" in joined
    )


def _is_swiglu_group(paths: tp.Sequence[str]) -> bool:
    names = {path.rsplit(".", 1)[-1].lower() for path in paths}
    known_pairs = (
        {"linear_1", "linear_3"},
        {"gate_proj", "up_proj"},
        {"w1", "w3"},
    )
    return len(paths) == 2 and any(pair.issubset(names) for pair in known_pairs)


def _call_counts(trace: GraphTrace) -> Counter[str]:
    return Counter(call.path for call in trace.modules)


def _linear_calls(trace: GraphTrace) -> list[GraphModuleCall]:
    return [call for call in trace.modules if call.module_type.endswith((".Linear", ".ShiftedLinear"))]


def _split_output_widths(
    consumer: tp.Any,
    *,
    operators: dict[str, tp.Any],
    tensors: dict[str, tp.Any],
) -> list[int]:
    """Flatten partition-only split chains without crossing module boundaries."""
    dim = consumer.metadata.get("dim", -1)

    def visit(tensor_id: str) -> list[int]:
        tensor = tensors[tensor_id]
        nested = [
            operators[consumer_id]
            for consumer_id in tensor.consumers
            if consumer_id in operators
            and operators[consumer_id].scope == consumer.scope
            and operators[consumer_id].metadata.get("dim", -1) == dim
            and any(token in operators[consumer_id].op.lower() for token in ("split", "chunk"))
        ]
        if len(nested) == 1:
            return [width for output_id in nested[0].outputs for width in visit(output_id)]
        return [tensor.shape[dim]]

    return [width for output_id in consumer.outputs for width in visit(output_id)]


def discover_graph_transforms(
    trace: GraphTrace,
    model: nn.Module | None = None,
    *,
    tier_resolver: tp.Callable[[str], str] | None = None,
) -> GraphTransformSpec:
    """Match the five graph families and retain auditable skip reasons."""
    tier_resolver = tier_resolver or (lambda _path: "default")
    operators = {call.id: call for call in trace.operators}
    tensors = {tensor.id: tensor for tensor in trace.tensors}
    call_counts = _call_counts(trace)
    linears = _linear_calls(trace)
    transforms: list[GraphTransform] = []
    skipped: list[SkippedTransform] = []
    claimed: set[str] = set()

    shared_inputs: dict[str, list[GraphModuleCall]] = defaultdict(list)
    for call in linears:
        if call.inputs:
            shared_inputs[call.inputs[0]].append(call)
    for calls in shared_inputs.values():
        paths = tuple(call.path for call in calls)
        if len(paths) < 2 or not (_is_qkv_group(paths) or _is_swiglu_group(paths)):
            continue
        kind = "fuse_swiglu" if _is_swiglu_group(paths) else "fuse_qkv"
        reused = [path for path in paths if call_counts[path] != 1]
        if reused:
            skipped.append(SkippedTransform(kind=kind, sources=paths, reason=f"reused modules: {reused}"))
            continue
        tiers = {tier_resolver(path) for path in paths}
        if len(tiers) != 1:
            skipped.append(SkippedTransform(kind=kind, sources=paths, reason=f"quantization tiers differ: {tiers}"))
            continue
        if model is not None:
            modules = [_resolve(model, path) for path in paths]
            biases = {getattr(module, "bias", None) is not None for module in modules}
            in_features = {getattr(module, "in_features", None) for module in modules}
            if len(biases) != 1 or len(in_features) != 1:
                skipped.append(
                    SkippedTransform(kind=kind, sources=paths, reason="bias or input width mismatch")
                )
                continue
        if kind == "fuse_qkv":
            target = _fused_qkv_target(paths)
            parameters = {"remove_sources": True}
        else:
            target = _common_parent(paths)
            parameters = {"projection_paths": list(paths)}
        transforms.append(
            GraphTransform(
                kind=kind,
                target=target,
                sources=paths,
                parameters=parameters,
                reason="linear projections share the same runtime input tensor",
            )
        )
        claimed.update(paths)

    for call in linears:
        if call.path in claimed or call_counts[call.path] != 1:
            continue
        if call.inputs:
            producer_id = tensors[call.inputs[0]].producer
            producer = operators.get(producer_id) if producer_id else None
            if producer is not None and "cat" in producer.op.lower() and producer.metadata.get("widths"):
                transforms.append(
                    GraphTransform(
                        kind="split_input",
                        target=call.path,
                        sources=(call.path,),
                        parameters={
                            "widths": producer.metadata["widths"],
                            "dim": producer.metadata.get("dim", -1),
                        },
                        reason="linear input is produced by cat from distinct tensor sources",
                    )
                )
                claimed.add(call.path)
                continue
            if producer is not None:
                op_name = producer.op.lower()
                activation = next((name for name in ("silu", "gelu", "mish", "relu") if name in op_name), None)
                if activation is not None:
                    lowerbound = FeedForwardConfigStruct.infer_lowerbound(activation)
                    if lowerbound is not None and lowerbound < 0:
                        transforms.append(
                            GraphTransform(
                                kind="shift_unsigned",
                                target=call.path,
                                sources=(call.path,),
                                parameters={"shift": -lowerbound, "activation": activation, "unsigned": True},
                                reason=f"input follows {activation} with known lower bound {lowerbound}",
                            )
                        )
                        claimed.add(call.path)
                        continue
        split_consumers = []
        for output_id in call.outputs:
            for consumer_id in tensors[output_id].consumers:
                consumer = operators.get(consumer_id)
                if consumer is not None and any(token in consumer.op.lower() for token in ("split", "chunk")):
                    split_consumers.append(consumer)
        if split_consumers:
            consumer = split_consumers[0]
            output_widths = _split_output_widths(consumer, operators=operators, tensors=tensors)
            transforms.append(
                GraphTransform(
                    kind="split_output",
                    target=call.path,
                    sources=(call.path,),
                    parameters={"widths": output_widths, "dim": consumer.metadata.get("dim", -1)},
                    reason="linear output is split into independently consumed tensor partitions",
                )
            )

    return GraphTransformSpec(
        model=trace.model_type,
        graph_fingerprint=trace.fingerprint,
        transforms=tuple(transforms),
        skipped=tuple(skipped),
        probe=trace.probe,
    )
