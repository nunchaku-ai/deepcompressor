# -*- coding: utf-8 -*-
"""Diffusion model weight quantization calibration module."""

import gc
import typing as tp

import torch
import torch.nn as nn
from tqdm import tqdm

from deepcompressor.app.diffusion.dist import greedy_task_assignments
from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.data.zero import ZeroPointDomain
from deepcompressor.nn.patch.linear import ShiftedLinear
from deepcompressor.nn.patch.lowrank import FINAL_QUALITY, LowRankBranch
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import DistributedRuntime, get_distributed_runtime

from ..nn.grouping import ProjectionGroup, iter_projection_groups
from ..nn.struct import (
    DiffusionBlockStruct,
    DiffusionModelStruct,
    DiffusionModuleStruct,
)
from .config import DiffusionQuantConfig
from .lowrank import apply_diffusion_branch_runtime, build_low_rank_branch_tasks, execute_low_rank_branch_tasks
from .quantizer import DiffusionWeightQuantizer
from .layer_visit import build_apply_residency, iter_layer_activations
from .sample_sharding import gptq_task_parallel_enabled
from .stage_checkpoint import StageCheckpoint
from .utils import get_needs_inputs_fn

__all__ = ["quantize_diffusion_weights", "load_diffusion_weights_state_dict"]


@torch.inference_mode()
def calibrate_diffusion_block_low_rank_branch(  # noqa: C901
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    config: DiffusionQuantConfig,
    branch_state_dict: dict[str, dict[str, torch.Tensor]],
    layer_cache: dict[str, IOTensorsCache] = None,
    layer_kwargs: dict[str, tp.Any] = None,
) -> None:
    """Calibrate low-rank branches for a block of a diffusion model.

    Args:
        layer (`DiffusionModuleStruct` or `DiffusionBlockStruct`):
            The block to calibrate.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        branch_state_dict (`dict[str, dict[str, torch.Tensor]]`):
            The state dict of the low-rank branches.
        layer_cache (`dict[str, IOTensorsCache]`, *optional*, defaults to `None`):
            The cache of the layer.
        layer_kwargs (`dict[str, tp.Any]`, *optional*, defaults to `None`):
            The keyword arguments for the layer.
    """
    assert config.wgts.low_rank is not None
    logger = tools.logging.getLogger(f"{__name__}.WeightQuantSVD")
    logger.debug("- Calibrating low-rank branches of block %s", layer.name)
    layer_cache = layer_cache or {}
    layer_kwargs = layer_kwargs or {}
    execute_low_rank_branch_tasks(
        build_low_rank_branch_tasks(layer, config, layer_kwargs),
        config,
        branch_state_dict,
        layer_cache,
        task_parallel=config.wgts.low_rank.task_parallel,
    )


@torch.inference_mode()
def update_diffusion_block_weight_quantizer_state_dict(
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    layer_cache: dict[str, IOTensorsCache],
    layer_kwargs: dict[str, tp.Any],
):
    """Update the state dict of the weight quantizers for a block of a diffusion model.

    Args:
        layer (`DiffusionModuleStruct` or `DiffusionBlockStruct`):
            The block to update.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        quantizer_state_dict (`dict[str, dict[str, torch.Tensor | float | None]]`):
            The state dict of the weight quantizers.
        layer_cache (`dict[str, IOTensorsCache]`):
            The cache of the layer.
        layer_kwargs (`dict[str, tp.Any]`):
            The keyword arguments for the layer.
    """
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    logger.debug("- Calibrating weights: block %s", layer.name)
    tools.logging.Formatter.indent_inc()
    for group in iter_projection_groups(layer, layer_kwargs=layer_kwargs):
        for module_key, module_name, module, eval_target in group.named_modules():
            config_wgts = config.wgts
            if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
                config_wgts = config.extra_wgts
            quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
            if not quantizer.is_enabled():
                logger.debug("- Skipping %s.weight", module_name)
                quantizer_state_dict.pop(module_name, None)
                continue
            if module_name in quantizer_state_dict:
                logger.debug("- Loading %s.weight quantizer", module_name)
                continue
            logger.debug("- Calibrating %s.weight quantizer", module_name)
            quantizer.calibrate_dynamic_range(
                module=module,
                inputs=layer_cache[group.input_cache_name].inputs if layer_cache else None,
                eval_inputs=layer_cache[eval_target.cache_name].inputs if layer_cache else None,
                eval_module=eval_target.module,
                eval_kwargs=eval_target.kwargs,
            )
            quantizer_state_dict[module_name] = quantizer.state_dict()
            gc.collect()
            torch.cuda.empty_cache()
    tools.logging.Formatter.indent_dec()


def _quantize_key_module_weight(
    task: ProjectionGroup,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    layer_cache: dict[str, IOTensorsCache],
    return_with_quant: bool,
    row_shard: tuple[int, int] | None = None,
):
    """Quantize one key module's weight without touching the module.

    ``row_shard`` names ``(rank, world_size)`` and asks for only that rank's share of the output
    rows. GPTQ eliminates along the input dimension and propagates each column's error into the
    columns after it, so that axis is serial; the output rows never read one another, so they are
    not. Only the GPTQ kernel takes it -- for anything else the whole weight is quantized, which
    is what the caller expects when it does not ask for a share.
    """
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    module_key, module_name, module = task.key, task.name, task.module
    logger.debug("- Quantizing %s.weight", module_name)
    config_wgts = config.wgts
    if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
        config_wgts = config.extra_wgts
    logger.debug("  + quant_dtype: %s", str(config_wgts.dtype))
    logger.debug("  + group_shape: %s", str(config_wgts.group_shapes))
    logger.debug("  + scale_dtype: %s", str(config_wgts.scale_dtypes))
    quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
    quantizer.load_state_dict(quantizer_state_dict[module_name], device=module.weight.device)
    extra = {"row_shard": row_shard} if row_shard is not None else {}
    return quantizer.quantize(
        module.weight.data,
        inputs=layer_cache[task.input_cache_name].inputs.front() if layer_cache else None,
        return_with_dequant=True,
        return_with_quant=return_with_quant,
        # Only here: the range search also goes through Quantizer.quantize, once per candidate,
        # and sweeping inside it would multiply its cost by the candidate count.
        scale_sweep=config_wgts.scale_sweep,
        scale_sweep_imatrix=config_wgts.scale_sweep_imatrix,
        **extra,
    )


def _apply_quantized_weight(
    task: ProjectionGroup,
    config: DiffusionQuantConfig,
    qweight: torch.Tensor,
) -> None:
    """Install a quantized weight, keeping the compensating low-rank branch if configured."""
    module_key, module_name, module = task.key, task.name, task.module
    if (
        config.wgts.enabled_low_rank
        and config.wgts.low_rank.is_enabled_for(module_key)
        and config.wgts.low_rank.compensate
        and config.wgts.low_rank.num_iters <= 1
    ):
        logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
        logger.debug("- Adding compensate low-rank branch to %s (side)", module_name)
        LowRankBranch(
            in_features=module.weight.shape[1],
            out_features=module.weight.shape[0],
            rank=config.wgts.low_rank.rank,
            weight=module.weight.data - qweight,
            # This branch is installed on the model rather than measured and discarded, so it
            # is factorised at the quality that ships.
            quality=FINAL_QUALITY,
        ).as_hook().register(module)
    module.weight.data = qweight


def _collect_scale_state_dict(
    param_name: str,
    config: DiffusionQuantConfig,
    result,
) -> dict[str, torch.Tensor | float | None]:
    scale_state_dict = dict(result.scale.state_dict(f"{param_name}.scale"))
    zero_name = "scaled_zero" if config.wgts.zero_point is ZeroPointDomain.PostScale else "zero"
    if isinstance(result.zero, torch.Tensor):
        scale_state_dict[f"{param_name}.{zero_name}"] = result.zero.to("cpu")
    else:
        scale_state_dict[f"{param_name}.{zero_name}"] = result.zero
    return scale_state_dict


def _gather_row_shards(task: ProjectionGroup, local: torch.Tensor, dist: DistributedRuntime) -> torch.Tensor:
    """Put a weight back together from the row shares the ranks each quantized.

    Broadcast rather than an all-gather because that is the primitive at hand, and the traffic is
    the same: every rank sends its own piece once. The shapes are exchanged first because an
    uneven split gives the earlier ranks one more row group than the later ones, and a receiver
    has to allocate before it can receive.
    """
    local = local.contiguous()
    shapes = dist.all_gather_object(tuple(local.shape))
    pieces = []
    for rank, shape in enumerate(shapes):
        piece = local if rank == dist.rank else torch.empty(shape, dtype=local.dtype, device=local.device)
        dist.broadcast_tensor_(piece, src=rank)
        pieces.append(piece)
    gathered = torch.cat(pieces, dim=0)
    weight = task.module.weight
    if gathered.shape != weight.shape or gathered.dtype != weight.dtype:
        raise RuntimeError(
            f"Row shards of {task.name} rebuilt a {tuple(gathered.shape)} {gathered.dtype} weight, "
            f"but the module holds {tuple(weight.shape)} {weight.dtype}."
        )
    return gathered


def _quantize_block_weights_across_ranks(
    name: str,
    tasks: list[ProjectionGroup],
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    layer_cache: dict[str, IOTensorsCache],
    return_with_scale_state_dict: bool,
    dist: DistributedRuntime,
) -> dict[str, torch.Tensor | float | None]:
    """Quantize a block's key modules one rank each, then republish every result.

    The key modules of a block are independent under GPTQ: each builds its Hessian from
    its own cached input, and the whole block's inputs were captured in a single forward
    before any of them was quantized. Splitting them over ranks therefore reproduces the
    serial result exactly, provided every rank ends up holding all of the new weights --
    the next block's calibration forward runs through them.
    """
    # A mismatched module list or a weight sitting on a different device type would make the ranks
    # pick different broadcasts and hang, so disagreement has to surface as an error.
    layout = [(task.name, task.module.weight.device.type) for task in tasks]
    peers = dist.all_gather_object((layout, return_with_scale_state_dict))
    for rank, (peer_layout, _) in enumerate(peers):
        if peer_layout != layout:
            raise RuntimeError(
                f"Rank {dist.rank} and rank {rank} disagree on the key modules of block {name} "
                f"({len(layout)} vs {len(peer_layout)} modules); GPTQ task parallelism requires an "
                "identical module list on identical device types on every rank."
            )
    if not tasks:
        return {}
    # Not every rank saves the model, but each scale is produced by whichever rank owns the module,
    # so if anyone wants the scales then everyone has to compute them.
    collect_scales = any(wants_scales for _, wants_scales in peers)

    costs = [task.module.weight.numel() for task in tasks]
    # A module larger than a rank's fair share is the block's floor: handing it to one rank leaves
    # the others waiting however many there are. Those get split by output rows across every rank
    # instead, and the rest are packed as before.
    # Splitting a module by output rows is sound inside the GPTQ kernel and wrong one layer up:
    # the quantizer applies the weight's full-size scale to whatever the kernel hands back, so a
    # slice returns and is multiplied by a scale for the whole matrix. The slice has to be taken
    # where the scale is sliced with it, which is above the quantizer rather than inside it. The
    # kernel keeps the capability -- it is correct and tested on its own -- and nothing asks for
    # it until the layer above can ask correctly. Modules are packed whole meanwhile, bounded by
    # the largest of them, which is the bound this was meant to remove.
    split_indexes: list[int] = []
    packed_indexes = [index for index in range(len(tasks)) if index not in set(split_indexes)]
    if split_indexes:
        logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
        logger.debug(
            "- splitting %d module(s) of %s by output rows across %d ranks; packing the other %d",
            len(split_indexes),
            name,
            dist.world_size,
            len(packed_indexes),
        )

    owners = greedy_task_assignments([costs[index] for index in packed_indexes], dist.world_size)
    owner_by_index = {
        packed_indexes[position]: assignment.rank
        for assignment in owners
        for position in assignment.indexes
    }
    local_results = {
        packed_indexes[position]: _quantize_key_module_weight(
            tasks[packed_indexes[position]], config, quantizer_state_dict, layer_cache, collect_scales
        )
        for position in owners[dist.rank].indexes
    }
    # Every rank takes a share of each split module, so these are computed by all of them.
    row_shards = {
        index: _quantize_key_module_weight(
            tasks[index],
            config,
            quantizer_state_dict,
            layer_cache,
            collect_scales,
            row_shard=(dist.rank, dist.world_size),
        )
        for index in split_indexes
    }
    gc.collect()
    torch.cuda.empty_cache()

    local_scales: dict[str, torch.Tensor | float | None] = {}
    for index, task in enumerate(tasks):
        module = task.module
        if index in row_shards:
            result = row_shards.pop(index)
            qweight = _gather_row_shards(task, result.data, dist)
            if collect_scales:
                local_scales.update(_collect_scale_state_dict(f"{task.name}.weight", config, result))
            del result
            _apply_quantized_weight(task, config, qweight)
            continue
        result = local_results.pop(index, None)
        if result is None:
            qweight = torch.empty_like(module.weight.data, memory_format=torch.contiguous_format)
        else:
            qweight = result.data.contiguous()
            if qweight.shape != module.weight.shape or qweight.dtype != module.weight.dtype:
                raise RuntimeError(
                    f"Quantized weight for {task.name} is {tuple(qweight.shape)} {qweight.dtype}, "
                    f"but the module holds {tuple(module.weight.shape)} {module.weight.dtype}; "
                    "task parallelism cannot republish it."
                )
            if collect_scales:
                local_scales.update(_collect_scale_state_dict(f"{task.name}.weight", config, result))
            del result
        dist.broadcast_tensor_(qweight, src=owner_by_index[index])
        _apply_quantized_weight(task, config, qweight)
    gc.collect()
    torch.cuda.empty_cache()

    if not collect_scales:
        return {}
    scale_state_dict: dict[str, torch.Tensor | float | None] = {}
    for shard in dist.all_gather_object(local_scales):
        scale_state_dict.update(shard)
    return scale_state_dict if return_with_scale_state_dict else {}


@torch.inference_mode()
def _assert_quantizers_are_covered(
    layer: tp.Any, quantizer_state_dict: dict[str, dict[str, torch.Tensor]]
) -> None:
    """Every weight this block would quantize has to have settings, or it is silently skipped.

    The task list is built from the names the state dict holds, so a module it does not mention
    produces no task, raises nothing, and stays in full precision. A cache written against a
    different structure -- a graph transform that fused something differently, a model that has
    since gained a projection -- is exactly the shape that misses a few and covers the rest.
    """
    wanted = [
        group.module_names[index]
        for group in iter_projection_groups(layer)
        for index in range(len(group))
    ]
    uncovered = [name for name in wanted if name not in quantizer_state_dict]
    if not uncovered or len(uncovered) == len(wanted):
        # None missing, or none present at all -- the latter is a block this configuration does
        # not quantize, which is a decision rather than a gap.
        return
    raise RuntimeError(
        f"the weight quantizer settings cover {len(wanted) - len(uncovered)} of {len(wanted)} "
        f"weights in this block, missing {', '.join(uncovered[:6])}"
        f"{' and others' if len(uncovered) > 6 else ''}. Those weights would be left in full "
        "precision without anything being raised. Regenerate the weight quantizer cache for this "
        "configuration."
    )


def quantize_diffusion_block_weights(
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    layer_cache: dict[str, IOTensorsCache] = None,
    return_with_scale_state_dict: bool = False,
    dist: DistributedRuntime | None = None,
) -> dict[str, torch.Tensor | float | None]:
    """Quantize the weights of a block of a diffusion model.

    Args:
        layer (`DiffusionModuleStruct` or `DiffusionBlockStruct`):
            The block to quantize.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        quantizer_state_dict (`dict[str, dict[str, torch.Tensor | float | None]]`):
            The state dict of the weight quantizers.
        layer_cache (`dict[str, IOTensorsCache]`, *optional*, defaults to `None`):
            The cache of the layer.
        return_with_scale_state_dict (`bool`, *optional*, defaults to `False`):
            Whether to return the scale state dict.
        dist (`DistributedRuntime`, *optional*, defaults to `None`):
            The distributed runtime used when GPTQ task parallelism is enabled.

    Returns:
        `dict[str, torch.Tensor | float | None]`:
            The scale state dict.
    """
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    logger.debug("- Quantizing weights: block %s", layer.name)
    layer_cache = layer_cache or {}
    # GPTQ quantizes one weight at a time, but from the input its whole group shares.
    tasks = [
        group.take(index)
        for group in iter_projection_groups(layer)
        for index in range(len(group))
        if group.module_names[index] in quantizer_state_dict
    ]
    _assert_quantizers_are_covered(layer, quantizer_state_dict)

    tools.logging.Formatter.indent_inc()
    try:
        if gptq_task_parallel_enabled(config, dist):
            return _quantize_block_weights_across_ranks(
                layer.name, tasks, config, quantizer_state_dict, layer_cache, return_with_scale_state_dict, dist
            )
        scale_state_dict: dict[str, torch.Tensor | float | None] = {}
        for task in tasks:
            result = _quantize_key_module_weight(
                task, config, quantizer_state_dict, layer_cache, return_with_scale_state_dict
            )
            if return_with_scale_state_dict:
                scale_state_dict.update(_collect_scale_state_dict(f"{task.name}.weight", config, result))
            _apply_quantized_weight(task, config, result.data)
            del result
            gc.collect()
            torch.cuda.empty_cache()
        return scale_state_dict
    finally:
        tools.logging.Formatter.indent_dec()


@torch.inference_mode()
def quantize_diffusion_weights(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]] | None = None,
    branch_state_dict: dict[str, dict[str, torch.Tensor]] | None = None,
    return_with_scale_state_dict: bool = False,
    branch_only: bool = False,
    dist: DistributedRuntime | None = None,
    checkpoints: "dict[str, StageCheckpoint] | None" = None,
) -> tuple[
    dict[str, dict[str, torch.Tensor | float | None]],
    dict[str, dict[str, torch.Tensor]],
    dict[str, torch.Tensor | float | None],
]:
    """Quantize the weights of a diffusion model.

    Args:
        model (`nn.Module` or `DiffusionModelStruct`):
            The diffusion model to quantize.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        quantizer_state_dict (`dict[str, dict[str, torch.Tensor | float | None]]`, *optional*, defaults to `None`):
            The state dict of the weight quantizers.
        branch_state_dict (`dict[str, dict[str, torch.Tensor]]`, *optional*, defaults to `None`):
            The state dict of the low-rank branches.
        return_with_scale_state_dict (`bool`, *optional*, defaults to `False`):
            Whether to return the scale state dict.
        dist (`DistributedRuntime`, *optional*, defaults to `None`):
            The distributed runtime used when GPTQ task parallelism is enabled.

    Returns:
        `tuple[
            dict[str, dict[str, torch.Tensor | float | None]],
            dict[str, dict[str, torch.Tensor]],
            dict[str, torch.Tensor | float | None]
        ]`:
            The state dict of the weight quantizers, the state dict of the low-rank branches, and the scale state dict.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    dist = dist or get_distributed_runtime(initialize=False)
    quantizer_state_dict = quantizer_state_dict or {}
    branch_state_dict = branch_state_dict or {}

    checkpoints = checkpoints or {}
    calibrate_diffusion_low_rank_branches(
        model, config, branch_state_dict=branch_state_dict, checkpoint=checkpoints.get("lowrank")
    )
    if branch_only:
        return quantizer_state_dict, branch_state_dict, {}
    calibrate_diffusion_weight_quantizers(
        model, config, quantizer_state_dict=quantizer_state_dict, checkpoint=checkpoints.get("wgts-range")
    )
    scale_state_dict = apply_diffusion_weight_quantization(
        model,
        config,
        quantizer_state_dict=quantizer_state_dict,
        return_with_scale_state_dict=return_with_scale_state_dict,
        dist=dist,
        checkpoint=checkpoints.get("gptq"),
    )
    return quantizer_state_dict, branch_state_dict, scale_state_dict


def _skips(model: DiffusionModelStruct, config: DiffusionQuantConfig) -> tuple[bool, bool]:
    """Whether the modules before and after the blocks are skipped, which sets the pass length."""
    return (
        all(key in config.wgts.skips for key in model.get_prev_module_keys()),
        all(key in config.wgts.skips for key in model.get_post_module_keys()),
    )


@torch.inference_mode()
def calibrate_diffusion_low_rank_branches(
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    branch_state_dict: dict[str, dict[str, torch.Tensor]],
    checkpoint: "StageCheckpoint | None" = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """Fit a low-rank branch to what each projection's weight quantizer will lose.

    One pass over the blocks. Separated from the passes that follow because it finishes on its
    own: what it produces is complete once the last block is done, and nothing later changes it.

    With a checkpoint, each block's branches are kept as the block finishes and a later run skips
    the blocks already done. Skipping is not free -- the pass still runs the model forward, because
    a block is calibrated on what the blocks before it produced -- but the forward is minutes where
    the search is hours, which is the whole difference between resuming and starting again.
    """
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    low_rank = config.wgts.low_rank
    if not (config.wgts.enabled_low_rank and (not low_rank.compensate or low_rank.num_iters > 1)):
        return branch_state_dict
    # A checkpoint that covers every block is a complete branch state, and the pass below takes
    # the same path it takes for a cache loaded from anywhere else.
    if checkpoint is not None and len(checkpoint.completed) >= model.num_blocks:
        branch_state_dict.update(checkpoint.load_all())
    logger.info("* Adding low-rank branches to weights")
    tools.logging.Formatter.indent_inc()
    with tools.logging.redirect_tqdm():
        if branch_state_dict:
            residency = build_apply_residency(config)
            for _, layer in tqdm(
                model.get_named_layers(skip_pre_modules=True, skip_post_modules=True).items(),
                desc="adding low-rank branches",
                leave=False,
                dynamic_ncols=True,
            ):
                with residency.held(layer.module):
                    calibrate_diffusion_block_low_rank_branch(
                        layer=layer, config=config, branch_state_dict=branch_state_dict
                    )
        else:
            if checkpoint is not None and checkpoint.completed:
                logger.info("- Resuming after %d block(s) already calibrated", len(checkpoint.completed))
            for name, (layer, layer_cache, layer_kwargs) in tqdm(
                iter_layer_activations(
                    model,
                    config,
                    needs_inputs_fn=get_needs_inputs_fn(model, config),
                    skip_pre_modules=True,
                    skip_post_modules=True,
                    cache_prefix="lowrank",
                ),
                desc="calibrating low-rank branches",
                leave=False,
                total=model.num_blocks,
                dynamic_ncols=True,
            ):
                if checkpoint is not None and checkpoint.has(name):
                    # Already searched, on a previous run. The branches still have to be attached
                    # -- the blocks after this one are calibrated on what this one now produces.
                    branch_state_dict.update(checkpoint.load(name))
                    calibrate_diffusion_block_low_rank_branch(
                        layer=layer, config=config, branch_state_dict=branch_state_dict
                    )
                    continue
                known = set(branch_state_dict)
                calibrate_diffusion_block_low_rank_branch(
                    layer=layer,
                    config=config,
                    branch_state_dict=branch_state_dict,
                    layer_cache=layer_cache,
                    layer_kwargs=layer_kwargs,
                )
                if checkpoint is not None:
                    checkpoint.record(
                        name, {key: value for key, value in branch_state_dict.items() if key not in known}
                    )
    tools.logging.Formatter.indent_dec()
    return branch_state_dict


@torch.inference_mode()
def calibrate_diffusion_weight_quantizers(
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    checkpoint: "StageCheckpoint | None" = None,
) -> dict[str, dict[str, torch.Tensor | float | None]]:
    """Settle each weight quantizer's range. A second pass, and complete on its own.

    Nothing here changes the model, so a block that a previous run settled is skipped outright --
    unlike the passes on either side, which have to reapply what they skip.
    """
    if quantizer_state_dict:
        return quantizer_state_dict
    if checkpoint is not None:
        quantizer_state_dict.update(checkpoint.load_all())
        if checkpoint.completed:
            tools.logging.getLogger(f"{__name__}.WeightQuant").info(
                "- Resuming after %d block(s) already settled", len(checkpoint.completed)
            )
    skip_pre_modules, skip_post_modules = _skips(model, config)
    layers = model.get_named_layers(skip_pre_modules=skip_pre_modules, skip_post_modules=skip_post_modules)
    # Activations are collected by running the model, which is the expensive half of this pass --
    # and it is pure waste when every block is going to be skipped. A resumed run used to pay it
    # in full to arrive at a loop that did nothing, so a stage that was finished still cost the
    # forward over every block of it.
    needs_activations = config.wgts.needs_calib_data and not _checkpoint_covers(checkpoint, layers)
    with tools.logging.redirect_tqdm():
        if needs_activations:
            iterable = iter_layer_activations(
                model,
                config,
                needs_inputs_fn=get_needs_inputs_fn(model, config),
                skip_pre_modules=skip_pre_modules,
                skip_post_modules=skip_post_modules,
                cache_prefix="wgts-range",
            )
        else:
            iterable = map(lambda kv: (kv[0], (kv[1], {}, {})), layers.items())  # noqa: C417
        for name, (layer, layer_cache, layer_kwargs) in tqdm(
            iterable,
            desc="calibrating weight quantizers",
            leave=False,
            total=model.num_blocks + int(not skip_post_modules) + int(not skip_pre_modules) * 3,
            dynamic_ncols=True,
        ):
            if checkpoint is not None and checkpoint.has(name):
                continue
            known = set(quantizer_state_dict)
            update_diffusion_block_weight_quantizer_state_dict(
                layer=layer,
                config=config,
                quantizer_state_dict=quantizer_state_dict,
                layer_cache=layer_cache,
                layer_kwargs=layer_kwargs,
            )
            if checkpoint is not None:
                checkpoint.record(
                    name, {key: value for key, value in quantizer_state_dict.items() if key not in known}
                )
    return quantizer_state_dict


def _checkpoint_covers(checkpoint: "StageCheckpoint | None", names: "tp.Iterable[str]") -> bool:
    """Whether a previous run finished every layer this pass would visit.

    Asked by name rather than by count. The count a pass visits is the blocks plus whichever of
    the pre- and post-modules it does not skip, and that arithmetic is written out in three places
    already; a name that is present is present whatever the arithmetic says.
    """
    return checkpoint is not None and all(checkpoint.has(name) for name in names)


def _collect_block_weights(
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    scales: dict[str, torch.Tensor | float | None],
) -> dict[str, tp.Any]:
    """What a block looks like once it has been quantized: its weights, and its scales.

    Kept on the host. The weights are the point -- this pass replaces them, so unlike the passes
    before it there is no setting to recompute them from, and a block that is not kept has to be
    quantized again from its activations.
    """
    weights = {}
    for _key, module_name, module, _parent, _field in layer.named_key_modules():
        module = module.linear if isinstance(module, ShiftedLinear) else module
        if getattr(module, "weight", None) is not None:
            weights[module_name] = module.weight.data.detach().to("cpu", copy=True)
    return {"weights": weights, "scales": dict(scales)}


def _restore_block_weights(
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    kept: dict[str, tp.Any],
) -> dict[str, torch.Tensor | float | None]:
    """Put a block that a previous run quantized back the way it left it.

    The blocks after this one are quantized on activations that come through this one, so a
    resumed run has to restore it before going on -- skipping it entirely would calibrate the
    rest of the model against weights it will never be run with.
    """
    weights = kept["weights"]
    restored = 0
    for _key, module_name, module, _parent, _field in layer.named_key_modules():
        module = module.linear if isinstance(module, ShiftedLinear) else module
        saved = weights.get(module_name)
        if saved is None or getattr(module, "weight", None) is None:
            continue
        if tuple(saved.shape) != tuple(module.weight.shape):
            raise RuntimeError(
                f"the checkpoint holds a {tuple(saved.shape)} weight for {module_name}, but the "
                f"module is {tuple(module.weight.shape)}; the model is not the one it was written for"
            )
        module.weight.data.copy_(saved.to(device=module.weight.device, dtype=module.weight.dtype))
        restored += 1
    if restored != len(weights):
        raise RuntimeError(
            f"the checkpoint holds {len(weights)} weights for this block but {restored} were "
            "restored; the block's modules are not the ones it was written for"
        )
    return kept["scales"]


@torch.inference_mode()
def apply_diffusion_weight_quantization(
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    return_with_scale_state_dict: bool = False,
    dist: DistributedRuntime | None = None,
    checkpoint: "StageCheckpoint | None" = None,
) -> dict[str, torch.Tensor | float | None]:
    """Replace every weight with its quantized value, running GPTQ where it is enabled.

    The third pass, and the one that changes the model: a block is quantized on activations that
    came through the blocks already quantized before it, which is why it cannot be merged with
    either pass above.

    Its checkpoint holds the quantized weights themselves, not settings. The passes before it can
    recompute a block from a setting; this one replaces what it would have recomputed from, so
    keeping a block means keeping what it produced. That costs the size of the model on disk and
    is worth it for the same reason as the others: a neighbour taking the card at the fortieth
    block of forty-six otherwise costs all forty.
    """
    dist = dist or get_distributed_runtime(initialize=False)
    skip_pre_modules, skip_post_modules = _skips(model, config)
    scale_state_dict: dict[str, torch.Tensor | float | None] = {}
    layers = model.get_named_layers(skip_pre_modules=skip_pre_modules, skip_post_modules=skip_post_modules)
    # Restoring a checkpointed block writes weights the checkpoint already holds, and reads no
    # activations to do it -- so a run that restores every block has nothing to collect them for.
    if config.wgts.enabled_gptq and not _checkpoint_covers(checkpoint, layers):
        iterable = iter_layer_activations(
            model,
            config,
            needs_inputs_fn=get_needs_inputs_fn(model, config),
            skip_pre_modules=skip_pre_modules,
            skip_post_modules=skip_post_modules,
            cache_prefix="gptq",
            # This is the pass that replaces weights, so it is the one where replaying a block
            # after it is quantized changes anything: without it the next block is calibrated on
            # activations that came through an unquantized predecessor, which on this model
            # reaches 9.4% by the last block.
            replay_after_yield=config.calib.replay_quantized,
        )
    else:
        iterable = map(lambda kv: (kv[0], (kv[1], {}, {})), layers.items())  # noqa: C417
    for name, (layer, layer_cache, _) in tqdm(
        iterable,
        desc="quantizing weights",
        leave=False,
        total=model.num_blocks + int(not skip_post_modules) + int(not skip_pre_modules) * 3,
        dynamic_ncols=True,
    ):
        if checkpoint is not None and checkpoint.has(name):
            scale_state_dict.update(_restore_block_weights(layer, checkpoint.load(name)))
            continue
        layer_scales = quantize_diffusion_block_weights(
            layer=layer,
            config=config,
            layer_cache=layer_cache,
            quantizer_state_dict=quantizer_state_dict,
            return_with_scale_state_dict=return_with_scale_state_dict,
            dist=dist,
        )
        scale_state_dict.update(layer_scales)
        if checkpoint is not None:
            checkpoint.record(name, _collect_block_weights(layer, layer_scales))
    return scale_state_dict


@torch.inference_mode()
def load_diffusion_weights_state_dict(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    state_dict: dict[str, torch.Tensor],
    branch_state_dict: dict[str, dict[str, torch.Tensor]] | None = None,
) -> None:
    """Load the state dict of the weights of a diffusion model.

    Args:
        model (`nn.Module` or `DiffusionModelStruct`):
            The diffusion model to load the weights.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        state_dict (`dict[str, torch.Tensor]`):
            The state dict of the weights.
        branch_state_dict (`dict[str, dict[str, torch.Tensor]]`):
            The state dict of the low-rank branches.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    # Weights first, runtime second -- though the order no longer matters, which is the
    # point: the branch hooks are attached without touching the weights, so nothing here
    # depends on a later load overwriting a transient wrong state.
    model.module.load_state_dict(state_dict)
    if config.enabled_wgts and config.wgts.enabled_low_rank:
        assert branch_state_dict is not None
        apply_diffusion_branch_runtime(model, config, branch_state_dict)
    gc.collect()
    torch.cuda.empty_cache()
