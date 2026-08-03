# -*- coding: utf-8 -*-
"""Runtime graph probing and auditable model transformations."""

import importlib

__all__ = [
    "GraphProbe",
    "GraphTrace",
    "GraphTransform",
    "GraphTransformSpec",
    "SkippedTransform",
    "apply_graph_transforms",
    "assert_transform_equivalent",
    "discover_graph_transforms",
    "probe_module",
    "prepare_graph_transforms",
]

_EXPORT_MODULES = {
    "GraphProbe": ".probe",
    "probe_module": ".probe",
    "GraphTrace": ".spec",
    "GraphTransform": ".spec",
    "GraphTransformSpec": ".spec",
    "SkippedTransform": ".spec",
    "discover_graph_transforms": ".patterns",
    "apply_graph_transforms": ".transform",
    "assert_transform_equivalent": ".transform",
    "prepare_graph_transforms": ".workflow",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value
