# -*- coding: utf-8 -*-
"""Building, attaching and committing the on-disk weight store for a PTQ run.

The store itself (`deepcompressor.nn.weight_store.WeightStore`) knows nothing about
quantization; this module binds it to the run: which config fields name the checkpoint and
scratch directories, which calibration passes write overlays and in what order, and the
commit protocol that keeps every rank's in-memory weights and the overlay in step.
"""

import os
import shutil

import torch.nn as nn

from deepcompressor.nn.residency import ModuleResidency
from deepcompressor.nn.weight_store import WeightStore
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import DistributedRuntime, get_distributed_runtime

from ..nn.struct import DiffusionBlockStruct
from .config import DiffusionQuantConfig
from .sample_sharding import _collectives_ready

__all__ = ["attach_weight_store", "build_weight_store"]

#: The overlays, in the order the passes that write them run. Every pass that iterates
#: layers writes one, read-only or not: a commit writes the layer as the pass saw it and
#: restores to that file, so a restore can never land on a version older than memory --
#: which it otherwise would whenever an earlier mutating pass took a load-from-cache path
#: that bypasses the iterator and leaves the overlay behind the model.
_WEIGHT_STORE_STAGES = ("smooth", "lowrank", "wgts-range", "gptq")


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
