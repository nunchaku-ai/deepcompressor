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
from deepcompressor.nn.weight_store import WeightStore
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
    "attach_weight_store",
    "build_layer_residency",
    "build_weight_store",
    "gptq_task_parallel_enabled",
    "iter_layer_activations",
    "sample_sharding_enabled",
]

#: The overlays, in the order the passes that write them run. Every pass that iterates
#: layers writes one, read-only or not: a commit writes the layer as the pass saw it and
#: restores to that file, so a restore can never land on a version older than memory --
#: which it otherwise would whenever an earlier mutating pass took a load-from-cache path
#: that bypasses the iterator and leaves the overlay behind the model.
_WEIGHT_STORE_STAGES = ("smooth", "lowrank", "wgts-range", "gptq")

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


def build_weight_store(config: DiffusionQuantConfig) -> WeightStore | None:
    """Build the on-disk weight store, or `None` when the run does not use one.

    Cheap to call once per pass: construction reads file headers, not tensors, so every
    pass building its own instance sees whatever overlays earlier passes wrote without any
    shared object to thread through.
    """
    checkpoint_dir = getattr(config.calib, "weight_store_checkpoint", "")
    scratch_dir = getattr(config.calib, "weight_store_scratch", "")
    if not checkpoint_dir:
        return None
    if not scratch_dir:
        raise ValueError("quant.calib.weight_store_checkpoint is set but weight_store_scratch is not")
    if not config.calib.offload_layers:
        # On-device parameters are not views and a restore would skip them; the store only
        # pays off when the blocks live on the host between visits.
        tools.logging.getLogger(__name__).warning(
            "- quant.calib.weight_store_checkpoint is set but offload_layers is not; ignoring the store"
        )
        return None
    shards = sorted(
        os.path.join(checkpoint_dir, entry)
        for entry in os.listdir(checkpoint_dir)
        if entry.endswith(".safetensors")
    )
    if not shards:
        raise ValueError(f"no safetensors shards in weight_store_checkpoint {checkpoint_dir!r}")
    return WeightStore(shards, scratch_dir, stages=_WEIGHT_STORE_STAGES)


def attach_weight_store(
    raw_model: nn.Module, config: DiffusionQuantConfig, dist: DistributedRuntime | None = None
) -> WeightStore | None:
    """Reset the scratch overlay and rebase the model's parameters onto the checkpoint.

    Called once, after the model is built and placed: parameters still on the host -- the
    streamed blocks -- become file-backed views and their loaded copies are freed. The
    verification read costs one pass over the checkpoint and refuses a swap that would
    silently revert a weight the loader changed (a converted dtype ends up skipped, not
    reverted, because its dtype no longer matches).
    """
    logger = tools.logging.getLogger(__name__)
    dist = dist or get_distributed_runtime(initialize=False)
    store = build_weight_store(config)
    if store is None:
        return None
    if not _collectives_ready(dist) or dist.is_main_process:
        for stage in store.stages:
            shutil.rmtree(os.path.join(store.scratch_dir, stage), ignore_errors=True)
    if _collectives_ready(dist):
        dist.barrier()
    store.refresh()
    swapped, skipped = store.attach(raw_model, verify=True)
    logger.info(
        "- Weight store: %d parameters rebased to memory-mapped views (%d left resident), scratch at %s",
        swapped,
        len(skipped),
        store.scratch_dir,
    )
    return store


def _commit_layer(
    store: WeightStore | None,
    residency: ModuleResidency,
    layer: "DiffusionBlockStruct | nn.Module",
    layer_name: str,
    *,
    stage: str,
    dist: DistributedRuntime | None,
) -> None:
    """Persist a visited layer to the overlay and swap every rank back to views of it.

    Unconditionally: the layer is written as this pass saw it, then restored to views of
    exactly that file. Restoring to anything older than memory is how the first A/B run
    lost its smoothing scales -- an earlier pass had applied them through a code path that
    never touches the overlay -- so the only version a restore may resolve to is the one
    this commit just wrote.
    """
    if store is None or stage not in store.stages:
        return
    module = layer.module if isinstance(layer, DiffusionBlockStruct) else layer
    if not isinstance(module, nn.Module):
        return
    # The visit holds the layer on the device; the writeback and the view swap both want it
    # on the host, and want the release's copy-back to happen before them, not after.
    residency.release(module)
    if dist is None or dist.is_main_process:
        store.writeback(module, stage=stage, layer=layer_name)
    if dist is not None:
        dist.barrier()
    store.refresh()
    store.restore(module, prefix=layer_name)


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
