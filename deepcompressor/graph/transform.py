# -*- coding: utf-8 -*-
"""Apply serialized graph transformations to module ownership paths."""

import typing as tp

import torch
import torch.nn as nn

from deepcompressor.nn.patch.linear import (
    ConcatLinear,
    FusedQKVLinear,
    FusedSwiGLUFeedForward,
    ShiftedLinear,
    SplitOutputLinear,
)

from .spec import GraphTrace, GraphTransform, GraphTransformSpec

__all__ = [
    "apply_graph_transforms",
    "assert_transform_equivalent",
    "prune_graph_transform_sources",
    "resolve_owner_path",
]


def _get_child(owner: tp.Any, name: str) -> tp.Any:
    if isinstance(owner, (list, tuple, nn.ModuleList)) and name.isdigit():
        return owner[int(name)]
    if isinstance(owner, dict):
        return owner[name]
    return getattr(owner, name)


def _set_child(owner: tp.Any, name: str, value: tp.Any) -> None:
    if isinstance(owner, (list, nn.ModuleList)) and name.isdigit():
        owner[int(name)] = value
    elif isinstance(owner, dict):
        owner[name] = value
    else:
        setattr(owner, name, value)


def _delete_child(owner: tp.Any, name: str) -> None:
    if isinstance(owner, dict):
        del owner[name]
    else:
        delattr(owner, name)


def resolve_owner_path(root: tp.Any, path: str) -> tp.Any:
    value = root
    for name in filter(None, path.split(".")):
        value = _get_child(value, name)
    return value


def _resolve_parent(root: tp.Any, path: str) -> tuple[tp.Any, str]:
    if not path:
        raise ValueError("cannot replace the root module without an owner path")
    parent_path, _, name = path.rpartition(".")
    return resolve_owner_path(root, parent_path), name


def _apply_fuse_qkv(model: nn.Module, transform: GraphTransform) -> None:
    target_parent, target_name = _resolve_parent(model, transform.target)
    dispatch = transform.parameters.get("dispatch") or getattr(
        target_parent, "_deepcompressor_qkv_dispatch", None
    )
    if dispatch == "native_fuse_projections" or (
        dispatch is None and callable(getattr(target_parent, "fuse_projections", None))
    ):
        source_names = tuple(path.rsplit(".", 1)[-1] for path in transform.sources)
        expected_targets = {
            ("to_q", "to_k", "to_v"): "to_qkv",
            ("add_q_proj", "add_k_proj", "add_v_proj"): "to_added_qkv",
        }
        expected_target = expected_targets.get(source_names)
        if expected_target != target_name:
            raise RuntimeError(
                f"native fused-QKV target must be {expected_target!r}, got {transform.target!r}"
            )
        if not hasattr(target_parent, target_name):
            target_parent.fuse_projections()
        fused = getattr(target_parent, target_name, None)
        if not isinstance(fused, nn.Linear) or not getattr(target_parent, "fused_projections", False):
            raise RuntimeError(f"native fuse_projections did not activate {transform.target}")
        return
    if dispatch != "target_presence":
        raise RuntimeError(f"fuse_qkv owner does not declare a dispatch contract: {transform.target}")
    if hasattr(target_parent, target_name):
        existing = getattr(target_parent, target_name)
        if isinstance(existing, FusedQKVLinear):
            return
        raise RuntimeError(f"graph transform target already exists: {transform.target}")
    linears = [resolve_owner_path(model, path) for path in transform.sources]
    if not all(isinstance(linear, nn.Linear) for linear in linears):
        raise TypeError(f"fuse_qkv sources must be Linear modules: {transform.sources}")
    _set_child(target_parent, target_name, FusedQKVLinear.from_linears(linears))


def prune_graph_transform_sources(
    model: nn.Module,
    spec: GraphTransformSpec,
    *,
    verification_args: tuple[tp.Any, ...] | None = None,
    verification_kwargs: dict[str, tp.Any] | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> tuple[str, ...]:
    """Remove fused sources and optionally prove the pruned model still runs equivalently."""
    expected = None
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    if verification_args is not None:
        with torch.inference_mode():
            expected = model(*verification_args, **(verification_kwargs or {}))
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    removed: list[tuple[str, tp.Any, str, tp.Any]] = []
    for transform in spec.transforms:
        if transform.kind != "fuse_qkv" or not transform.parameters.get("remove_sources", False):
            continue
        for path in transform.sources:
            source_parent, source_name = _resolve_parent(model, path)
            if hasattr(source_parent, source_name):
                source = _get_child(source_parent, source_name)
                _delete_child(source_parent, source_name)
                removed.append((path, source_parent, source_name, source))
    if expected is not None:
        try:
            with torch.inference_mode():
                actual = model(*verification_args, **(verification_kwargs or {}))
            _assert_tree_close(actual, expected, rtol=rtol, atol=atol)
        except BaseException:
            for _, parent, name, source in removed:
                _set_child(parent, name, source)
            raise
    return tuple(path for path, _, _, _ in removed)


def _swiglu_down_path(transform: GraphTransform) -> str:
    if "down" in transform.parameters:
        return str(transform.parameters["down"])
    first = transform.sources[0]
    parent, _, name = first.rpartition(".")
    names = {path.rpartition(".")[-1] for path in transform.sources}
    if {"linear_1", "linear_3"}.issubset(names):
        down_name = "linear_2"
    elif {"gate_proj", "up_proj"}.issubset(names):
        down_name = "down_proj"
    elif {"w1", "w3"}.issubset(names):
        down_name = "w2"
    else:
        raise ValueError(f"cannot infer SwiGLU down projection from {transform.sources}")
    return f"{parent}.{down_name}" if parent else down_name


def _apply_fuse_swiglu(model: nn.Module, transform: GraphTransform) -> None:
    owner = resolve_owner_path(model, transform.target)
    projections = [resolve_owner_path(model, path) for path in transform.sources]
    down = resolve_owner_path(model, _swiglu_down_path(transform))
    activation_name = str(transform.parameters.get("activation", "activation"))
    activation = getattr(owner, activation_name, None)
    if activation is None:
        activation = getattr(owner, "act_fn", None)
    if activation is None:
        activation = getattr(owner, "swiglu", None)
    if not all(isinstance(module, nn.Linear) for module in (*projections, down)) or activation is None:
        raise TypeError(f"invalid SwiGLU transform at {transform.target}")
    fused = FusedSwiGLUFeedForward(projections[0], down, projections[1], activation)
    parent, name = _resolve_parent(model, transform.target)
    _set_child(parent, name, fused)


def _apply_transform(model: nn.Module, transform: GraphTransform) -> None:
    if transform.kind == "fuse_qkv":
        _apply_fuse_qkv(model, transform)
        return
    if transform.kind == "fuse_swiglu":
        _apply_fuse_swiglu(model, transform)
        return
    parent, name = _resolve_parent(model, transform.target)
    module = _get_child(parent, name)
    if transform.kind == "split_input":
        if isinstance(module, ConcatLinear):
            return
        if not isinstance(module, nn.Linear):
            raise TypeError(f"split_input target must be Linear: {transform.target}")
        widths = list(transform.parameters["widths"])
        dim = int(transform.parameters.get("dim", -1))
        rank = transform.parameters.get("rank")
        if (dim != -1 and (rank is None or dim % int(rank) != int(rank) - 1)) or sum(widths) != module.in_features:
            raise ValueError(f"split_input axis/widths do not match Linear features: {transform.target}")
        replacement = ConcatLinear.from_linear(module, widths[:-1])
    elif transform.kind == "split_output":
        if isinstance(module, SplitOutputLinear):
            return
        if not isinstance(module, nn.Linear):
            raise TypeError(f"split_output target must be Linear: {transform.target}")
        widths = list(transform.parameters["widths"])
        dim = int(transform.parameters.get("dim", -1))
        rank = transform.parameters.get("rank")
        if (dim != -1 and (rank is None or dim % int(rank) != int(rank) - 1)) or sum(widths) != module.out_features:
            raise ValueError(f"split_output axis/widths do not match Linear features: {transform.target}")
        replacement = SplitOutputLinear.from_linear(module, widths[:-1])
    elif transform.kind == "shift_unsigned":
        if isinstance(module, ShiftedLinear):
            module.linear.unsigned = bool(transform.parameters.get("unsigned", False))
            return
        if not isinstance(module, nn.Linear):
            raise TypeError(f"shift_unsigned target must be Linear: {transform.target}")
        replacement = ShiftedLinear.from_linear(module, transform.parameters["shift"])
        replacement.linear.unsigned = bool(transform.parameters.get("unsigned", False))
    else:
        raise ValueError(f"unknown graph transform kind: {transform.kind}")
    _set_child(parent, name, replacement)


def apply_graph_transforms(
    model: nn.Module,
    spec: GraphTransformSpec,
    *,
    trace: GraphTrace | None = None,
    kinds: tp.Container[str] | None = None,
) -> tuple[GraphTransform, ...]:
    if trace is not None:
        spec.validate_trace(trace)
    applied = []
    for transform in spec.transforms:
        if kinds is not None and transform.kind not in kinds:
            continue
        _apply_transform(model, transform)
        applied.append(transform)
    return tuple(applied)


def _assert_tree_close(actual: tp.Any, expected: tp.Any, *, rtol: float, atol: float) -> None:
    if isinstance(actual, torch.Tensor):
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        except AssertionError:
            if actual.dtype not in (torch.float16, torch.bfloat16) or expected.dtype != actual.dtype:
                raise
            actual_float = actual.float().flatten()
            expected_float = expected.float().flatten()
            if not torch.isfinite(actual_float).all() or not torch.isfinite(expected_float).all():
                raise
            error = actual_float - expected_float
            expected_norm = torch.linalg.vector_norm(expected_float)
            error_norm = torch.linalg.vector_norm(error)
            relative_l2 = error_norm / expected_norm.clamp_min(torch.finfo(torch.float32).tiny)
            cosine = torch.nn.functional.cosine_similarity(actual_float, expected_float, dim=0)
            epsilon = torch.finfo(actual.dtype).eps
            max_error = error.abs().max()
            max_reference = expected_float.abs().max().clamp_min(1.0)
            if (
                relative_l2 > 0.025
                or cosine < 0.999
                or max_error > 16 * epsilon * max_reference
            ):
                raise
    elif isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f"output keys differ: {actual.keys()} != {expected.keys()}")
        for key in actual:
            _assert_tree_close(actual[key], expected[key], rtol=rtol, atol=atol)
    elif isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f"output lengths differ: {len(actual)} != {len(expected)}")
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_tree_close(actual_item, expected_item, rtol=rtol, atol=atol)
    elif actual != expected:
        raise AssertionError(f"outputs differ: {actual!r} != {expected!r}")


def assert_transform_equivalent(
    model: nn.Module,
    spec: GraphTransformSpec,
    *args: tp.Any,
    trace: GraphTrace | None = None,
    kinds: tp.Container[str] | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    **kwargs: tp.Any,
) -> tuple[GraphTransform, ...]:
    """Apply a spec in place and assert an equivalent forward on the same inputs."""
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    with torch.inference_mode():
        expected = model(*args, **kwargs)
    torch.random.set_rng_state(cpu_rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state_all(cuda_rng_state)
    applied = apply_graph_transforms(model, spec, trace=trace, kinds=kinds)
    with torch.inference_mode():
        actual = model(*args, **kwargs)
    _assert_tree_close(actual, expected, rtol=rtol, atol=atol)
    return applied
