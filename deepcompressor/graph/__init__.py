# -*- coding: utf-8 -*-
"""Runtime graph probing and auditable model transformations."""

import importlib

__all__ = [
    "GraphProbe",
    "GraphTrace",
    "GraphTransform",
    "GraphTransformSpec",
    "SkippedTransform",
    "StructureEvidence",
    "StructureValidationReport",
    "apply_graph_transforms",
    "assert_transform_equivalent",
    "prune_graph_transform_sources",
    "discover_graph_transforms",
    "probe_module",
    "prepare_graph_transforms",
    "derive_structure_evidence",
    "compare_structure_to_struct",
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
    "prune_graph_transform_sources": ".transform",
    "prepare_graph_transforms": ".workflow",
    "StructureEvidence": ".structure",
    "StructureValidationReport": ".structure",
    "derive_structure_evidence": ".structure",
    "compare_structure_to_struct": ".structure",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value
