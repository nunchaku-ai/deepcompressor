# -*- coding: utf-8 -*-
"""Compatibility shim: the module split into the three concerns it was carrying.

- `layer_visit` -- the stage visit driver every calibration pass walks layers through
- `sample_sharding` -- predicates and guards for splitting work across ranks
- `store_setup` -- building, attaching and committing the on-disk weight store

Import from those modules directly; this one only re-exports the public names.
"""

from .layer_visit import build_layer_residency, iter_layer_activations  # noqa: F401
from .sample_sharding import gptq_task_parallel_enabled, sample_sharding_enabled  # noqa: F401
from .store_setup import attach_weight_store, build_weight_store  # noqa: F401

__all__ = [
    "attach_weight_store",
    "build_layer_residency",
    "build_weight_store",
    "gptq_task_parallel_enabled",
    "iter_layer_activations",
    "sample_sharding_enabled",
]
