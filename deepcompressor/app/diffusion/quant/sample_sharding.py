# -*- coding: utf-8 -*-
"""Predicates and guards for splitting calibration work across ranks.

Two axes are decided here: whether calibration samples are sharded over ranks
(`sample_sharding_enabled`) and whether GPTQ quantizes a block's key modules one rank each
(`gptq_task_parallel_enabled`). The kwargs fingerprint guard rejects datasets whose
auxiliary forward arguments differ across ranks, which would silently desynchronize
calibration.
"""

import hashlib
import json
import typing as tp

import torch

from deepcompressor.utils.distributed import DistributedRuntime

from .config import DiffusionQuantConfig

__all__ = ["gptq_task_parallel_enabled", "sample_sharding_enabled"]


def _collectives_ready(dist: DistributedRuntime | None) -> bool:
    return bool(
        dist is not None
        and dist.is_distributed
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )


def sample_sharding_enabled(config: DiffusionQuantConfig, dist: DistributedRuntime | None) -> bool:
    """Report whether calibration samples should be split across ranks."""
    return bool(config.calib.sample_sharding and _collectives_ready(dist))


def gptq_task_parallel_enabled(config: DiffusionQuantConfig, dist: DistributedRuntime | None) -> bool:
    """Report whether a block's key modules should be quantized one rank each."""
    return bool(
        config.enabled_wgts
        and config.wgts.enabled_gptq
        and config.wgts.kernel_gptq.task_parallel
        and _collectives_ready(dist)
    )


def _describe_kwarg(value: tp.Any) -> tp.Any:
    """Describe a forward keyword argument by value where possible, by type otherwise.

    Objects without a stable textual form fall back to their type name, since ``repr``
    embeds memory addresses that differ across processes for identical values.
    """
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device="cpu").contiguous()
        flat = tensor.reshape(-1).view(torch.uint8)
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(flat.numpy().tobytes()).hexdigest(),
        }
    if isinstance(value, dict):
        return {str(key): _describe_kwarg(item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_describe_kwarg(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def _layer_kwargs_fingerprint(layer_kwargs: dict[str, tp.Any]) -> str:
    encoded = json.dumps(_describe_kwarg(layer_kwargs), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _assert_same_layer_kwargs(layer_name: str, layer_kwargs: dict[str, tp.Any], dist: DistributedRuntime) -> None:
    """Reject per-rank forward keyword arguments that would desynchronize calibration.

    Every rank calibrates from the same gathered activations, so the models only stay in
    step if the auxiliary forward arguments also match. They are taken from each rank's
    first local sample, which differs once a dataset mixes resolutions or sequence lengths.
    """
    fingerprints = dist.all_gather_object(_layer_kwargs_fingerprint(layer_kwargs))
    if len(set(fingerprints)) != 1:
        raise RuntimeError(
            f"Layer {layer_name} received different forward keyword arguments on different ranks "
            f"({', '.join(f'rank {rank}: {value[:12]}' for rank, value in enumerate(fingerprints))}). "
            "Sample sharding requires every calibration sample to share them; "
            "disable quant.calib.sample_sharding for this dataset."
        )
