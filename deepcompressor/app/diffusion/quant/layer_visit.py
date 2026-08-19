# -*- coding: utf-8 -*-
"""The stage visit driver: one loop that every calibration pass walks layers through.

Each pass (smoothing, low-rank, range calibration, GPTQ) visits every layer once with its
activations in hand. This module owns that visit: where the layer lives while visited
(residency), whether the calibration samples are sharded over ranks and gathered back
through file shards, and the weight-store commit that runs after each visit.
"""

import gc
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
from .sample_sharding import _assert_same_layer_kwargs, _collectives_ready, sample_sharding_enabled
from .store_setup import _commit_layer, build_weight_store

__all__ = ["build_apply_residency", "build_layer_residency", "iter_layer_activations"]

_LayerYield = tuple[
    str,
    tuple[DiffusionBlockStruct | nn.Module, dict[str, IOTensorsCache], dict[str, tp.Any]],
]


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


def build_apply_residency(config: DiffusionQuantConfig) -> ModuleResidency:
    """The residency a cache-replay (apply) loop runs under.

    Historically the apply loops ran wherever the blocks lived -- the host, under
    offloading -- while the search loops hold each block on the device. bf16 arithmetic is
    not device-invariant, so the same cached scales applied on a different device give
    ulp-different weights, which GPTQ then amplifies into the deterministic cold/warm
    divergence. With ``quant.calib.apply_on_device`` set, an apply loop holds each block on
    the device exactly as the search loop does, and a cache-warm run converges bitwise to
    the cache-cold run that wrote the cache.
    """
    if getattr(getattr(config, "calib", None), "apply_on_device", False):
        return build_layer_residency(config, None)
    return ModuleResidency(torch.device("cpu"), enabled=False)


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
            The distributed runtime. With a weight store configured, every visited layer is
            written to this pass's overlay by the main process and every rank swapped back
            to views of that file.

    Yields:
        Generator of tuple of layer name and a tuple of the layer, its activation cache
        and its forward keyword arguments.
    """
    logger = tools.logging.getLogger(__name__)
    dist = dist or get_distributed_runtime(initialize=False)
    calib_loader = config.calib.build_loader()
    residency = build_layer_residency(config, dist)
    shard_samples = sample_sharding_enabled(config, dist)
    store = None if replay_after_yield else build_weight_store(config)
    if replay_after_yield and getattr(config.calib, "weight_store_checkpoint", ""):
        logger.warning(
            "- A weight store is configured but this pass replays layers after visiting them; "
            "replayed mutations cannot be committed to the overlay, so the store is not used here"
        )
    commit_dist = dist if _collectives_ready(dist) else None
    if not shard_samples:
        for layer_name, (layer, layer_cache, layer_kwargs) in calib_loader.iter_layer_activations(
            model,
            needs_inputs_fn=needs_inputs_fn,
            needs_outputs_fn=needs_outputs_fn,
            skip_pre_modules=skip_pre_modules,
            skip_post_modules=skip_post_modules,
            residency=residency,
            replay_after_yield=replay_after_yield,
        ):
            yield layer_name, (layer, layer_cache, layer_kwargs)
            _commit_layer(
                store,
                residency,
                layer,
                layer_name,
                stage=cache_prefix,
                dist=commit_dist,
            )
        return

    local_device = dist.device
    assert_same_dataset_fingerprint(calib_loader.dataset, dist)
    file_cache_dir = make_file_cache_dir(
        dist,
        # A stage name may contain a hyphen ("wgts-range"), which no shell can export in a
        # variable name, so the override would be unreachable for exactly the stage that
        # spills the most.
        env_var=f"DEEPCOMPRESSOR_{cache_prefix.upper().replace('-', '_')}_FILE_CACHE_DIR",
        prefix=f"{cache_prefix}-",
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

            _commit_layer(
                store,
                residency,
                layer,
                layer_name,
                stage=cache_prefix,
                dist=commit_dist,
            )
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
