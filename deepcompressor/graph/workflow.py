# -*- coding: utf-8 -*-
"""High-level graph spec refresh, validation, and application workflow."""

import os
import typing as tp

import torch.nn as nn

from .patterns import discover_graph_transforms
from .probe import probe_module
from .spec import GraphTrace, GraphTransformSpec
from .transform import assert_transform_equivalent

__all__ = ["prepare_graph_transforms"]


def prepare_graph_transforms(
    model: nn.Module,
    *args: tp.Any,
    spec_path: str | os.PathLike[str],
    refresh: bool = False,
    trace: GraphTrace | None = None,
    tier_resolver: tp.Callable[[str], str] | None = None,
    probe_config: dict[str, tp.Any] | None = None,
    **kwargs: tp.Any,
) -> GraphTransformSpec:
    """Probe, validate or refresh a graph spec, then apply with an allclose gate."""
    if trace is None:
        trace = probe_module(model, *args, probe_config=probe_config, **kwargs)
    if refresh or not os.path.exists(spec_path):
        spec = discover_graph_transforms(trace, model, tier_resolver=tier_resolver)
        spec.dump(spec_path)
    else:
        spec = GraphTransformSpec.load(spec_path)
        spec.validate_trace(trace)
    assert_transform_equivalent(model, spec, *args, trace=trace, **kwargs)
    return spec
