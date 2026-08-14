# -*- coding: utf-8 -*-
"""Parallel axes for diffusion PTQ calibration."""

import gc
import hashlib
import json
import os
import shutil
import typing as tp

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.dist import assert_same_dataset_fingerprint
from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.nn.residency import ModuleResidency
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import DistributedRuntime, get_distributed_runtime

from ..nn.struct import DiffusionBlockStruct, DiffusionModelStruct
from .config import DiffusionQuantConfig
from .file_cache import (
    clear_layer_cache,
    layer_cache_from_file_shards,
    layer_cache_to_file_shard,
    make_file_cache_dir,
)

__all__ = [
    "build_layer_residency",
    "gptq_task_parallel_enabled",
    "iter_layer_activations",
    "sample_sharding_enabled",
]

_LayerYield = tuple[
    str,
    tuple[DiffusionBlockStruct | nn.Module, dict[str, IOTensorsCache], dict[str, tp.Any]],
]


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


def build_layer_residency(config: DiffusionQuantConfig, dist: DistributedRuntime | None) -> ModuleResidency:
    """Decide where the layers live between the passes that run them.

    Every calibration pass goes through this module, so building the residency here is what
    makes one setting cover all of them.

    Args:
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        dist (`DistributedRuntime` or `None`):
            The distributed runtime, which names this rank's device.

    Returns:
        `ModuleResidency`:
            A residency that streams layers, or a disabled one that leaves them alone.
    """
    dist = dist or get_distributed_runtime(initialize=False)
    return ModuleResidency(dist.device, enabled=bool(config.calib.offload_layers))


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


def iter_layer_activations(
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    *,
    needs_inputs_fn: tp.Callable[[str, nn.Module], bool],
    needs_outputs_fn: tp.Callable[[str, nn.Module], bool] | None = None,
    skip_pre_modules: bool = True,
    skip_post_modules: bool = True,
    cache_prefix: str,
    dist: DistributedRuntime | None = None,
    replay_after_yield: bool = False,
) -> tp.Generator[_LayerYield, None, None]:
    """Iterate layer activations, splitting calibration samples across ranks when enabled.

    Without sharding this is a thin pass-through. With sharding every rank runs the
    calibration forward on its own slice of the dataset, spills the slice to a file shard
    and mmaps every rank's shard back, so the full activation set stays available to each
    rank at roughly the host memory cost of a single copy.

    Args:
        model (`DiffusionModelStruct`):
            The diffusion model.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        needs_inputs_fn (`Callable[[str, nn.Module], bool]`):
            Predicate deciding which module inputs to cache.
        needs_outputs_fn (`Callable[[str, nn.Module], bool]`, *optional*, defaults to `None`):
            Predicate deciding which module outputs to cache.
        skip_pre_modules (`bool`, *optional*, defaults to `True`):
            Whether to skip the modules before the transformer blocks.
        skip_post_modules (`bool`, *optional*, defaults to `True`):
            Whether to skip the modules after the transformer blocks.
        cache_prefix (`str`):
            Prefix identifying the calibration stage in the file cache directory name.
        dist (`DistributedRuntime`, *optional*, defaults to `None`):
            The distributed runtime.

    Yields:
        Generator of tuple of layer name and a tuple of the layer, its activation cache
        and its forward keyword arguments.
    """
    logger = tools.logging.getLogger(__name__)
    dist = dist or get_distributed_runtime(initialize=False)
    calib_loader = config.calib.build_loader()
    residency = build_layer_residency(config, dist)
    shard_samples = sample_sharding_enabled(config, dist)
    if not shard_samples:
        yield from calib_loader.iter_layer_activations(
            model,
            needs_inputs_fn=needs_inputs_fn,
            needs_outputs_fn=needs_outputs_fn,
            skip_pre_modules=skip_pre_modules,
            skip_post_modules=skip_post_modules,
            residency=residency,
            replay_after_yield=replay_after_yield,
        )
        return

    local_device = dist.device
    assert_same_dataset_fingerprint(calib_loader.dataset, dist)
    file_cache_dir = make_file_cache_dir(
        dist, env_var=f"DEEPCOMPRESSOR_{cache_prefix.upper()}_FILE_CACHE_DIR", prefix=f"{cache_prefix}-"
    )
    logger.info(
        "- Sharding %d calibration samples over %d ranks, spilling activations to %s",
        config.calib.num_samples,
        dist.world_size,
        file_cache_dir,
    )
    try:
        for layer_idx, (layer_name, (layer, layer_cache, layer_kwargs)) in enumerate(
            calib_loader.iter_layer_activations(
                model,
                needs_inputs_fn=needs_inputs_fn,
                needs_outputs_fn=needs_outputs_fn,
                skip_pre_modules=skip_pre_modules,
                skip_post_modules=skip_post_modules,
                residency=residency,
                replay_after_yield=replay_after_yield,
                sample_rank=dist.rank,
                sample_world_size=dist.world_size,
            )
        ):
            _assert_same_layer_kwargs(layer_name, layer_kwargs, dist)
            layer_dir = os.path.join(file_cache_dir, f"layer-{layer_idx:05d}")
            shard_dir = os.path.join(layer_dir, f"rank-{dist.rank}")
            shard_meta = layer_cache_to_file_shard(layer_cache, dirpath=shard_dir, rank=dist.rank)
            clear_layer_cache(layer_cache)
            del layer_cache
            gc.collect()
            shards = dist.all_gather_object(shard_meta)
            layer_cache = layer_cache_from_file_shards(shards, device=local_device)

            yield layer_name, (layer, layer_cache, layer_kwargs)

            clear_layer_cache(layer_cache)
            del layer_cache, shards, shard_meta
            gc.collect()
            dist.barrier()
            if dist.is_main_process:
                shutil.rmtree(layer_dir, ignore_errors=True)
            dist.barrier()
    finally:
        if dist.is_main_process and file_cache_dir:
            shutil.rmtree(file_cache_dir, ignore_errors=True)
