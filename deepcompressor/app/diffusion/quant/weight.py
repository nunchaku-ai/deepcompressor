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
from .lowrank import build_low_rank_branch_tasks, execute_low_rank_branch_tasks
from .quantizer import DiffusionWeightQuantizer
from .sharding import gptq_task_parallel_enabled, iter_layer_activations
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
    fair_share = sum(costs) / dist.world_size if dist.world_size else 0
    split_indexes = [index for index, cost in enumerate(costs) if cost > fair_share] if dist.world_size > 1 else []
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
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    dist = dist or get_distributed_runtime(initialize=False)
    quantizer_state_dict = quantizer_state_dict or {}
    branch_state_dict = branch_state_dict or {}

    if config.wgts.enabled_low_rank and (not config.wgts.low_rank.compensate or config.wgts.low_rank.num_iters > 1):
        logger.info("* Adding low-rank branches to weights")
        tools.logging.Formatter.indent_inc()
        with tools.logging.redirect_tqdm():
            if branch_state_dict:
                for _, layer in tqdm(
                    model.get_named_layers(skip_pre_modules=True, skip_post_modules=True).items(),
                    desc="adding low-rank branches",
                    leave=False,
                    dynamic_ncols=True,
                ):
                    calibrate_diffusion_block_low_rank_branch(
                        layer=layer, config=config, branch_state_dict=branch_state_dict
                    )
            else:
                for _, (layer, layer_cache, layer_kwargs) in tqdm(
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
                    calibrate_diffusion_block_low_rank_branch(
                        layer=layer,
                        config=config,
                        branch_state_dict=branch_state_dict,
                        layer_cache=layer_cache,
                        layer_kwargs=layer_kwargs,
                    )
        tools.logging.Formatter.indent_dec()

    if branch_only:
        return quantizer_state_dict, branch_state_dict, {}

    skip_pre_modules = all(key in config.wgts.skips for key in model.get_prev_module_keys())
    skip_post_modules = all(key in config.wgts.skips for key in model.get_post_module_keys())
    with tools.logging.redirect_tqdm():
        if not quantizer_state_dict:
            if config.wgts.needs_calib_data:
                iterable = iter_layer_activations(
                    model,
                    config,
                    needs_inputs_fn=get_needs_inputs_fn(model, config),
                    skip_pre_modules=skip_pre_modules,
                    skip_post_modules=skip_post_modules,
                    cache_prefix="wgts-range",
                )
            else:
                iterable = map(  # noqa: C417
                    lambda kv: (kv[0], (kv[1], {}, {})),
                    model.get_named_layers(
                        skip_pre_modules=skip_pre_modules, skip_post_modules=skip_post_modules
                    ).items(),
                )
            for _, (layer, layer_cache, layer_kwargs) in tqdm(
                iterable,
                desc="calibrating weight quantizers",
                leave=False,
                total=model.num_blocks + int(not skip_post_modules) + int(not skip_pre_modules) * 3,
                dynamic_ncols=True,
            ):
                update_diffusion_block_weight_quantizer_state_dict(
                    layer=layer,
                    config=config,
                    quantizer_state_dict=quantizer_state_dict,
                    layer_cache=layer_cache,
                    layer_kwargs=layer_kwargs,
                )
    scale_state_dict: dict[str, torch.Tensor | float | None] = {}
    if config.wgts.enabled_gptq:
        iterable = iter_layer_activations(
            model,
            config,
            needs_inputs_fn=get_needs_inputs_fn(model, config),
            skip_pre_modules=skip_pre_modules,
            skip_post_modules=skip_post_modules,
            cache_prefix="gptq",
        )
    else:
        iterable = map(  # noqa: C417
            lambda kv: (kv[0], (kv[1], {}, {})),
            model.get_named_layers(skip_pre_modules=skip_pre_modules, skip_post_modules=skip_post_modules).items(),
        )
    for _, (layer, layer_cache, _) in tqdm(
        iterable,
        desc="quantizing weights",
        leave=False,
        total=model.num_blocks + int(not skip_post_modules) + int(not skip_pre_modules) * 3,
        dynamic_ncols=True,
    ):
        layer_scale_state_dict = quantize_diffusion_block_weights(
            layer=layer,
            config=config,
            layer_cache=layer_cache,
            quantizer_state_dict=quantizer_state_dict,
            return_with_scale_state_dict=return_with_scale_state_dict,
            dist=dist,
        )
        scale_state_dict.update(layer_scale_state_dict)
    return quantizer_state_dict, branch_state_dict, scale_state_dict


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
    if config.enabled_wgts and config.wgts.enabled_low_rank:
        assert branch_state_dict is not None
        for _, layer in tqdm(
            model.get_named_layers(skip_pre_modules=True, skip_post_modules=True).items(),
            desc="adding low-rank branches",
            leave=False,
            dynamic_ncols=True,
        ):
            calibrate_diffusion_block_low_rank_branch(layer=layer, config=config, branch_state_dict=branch_state_dict)
    model.module.load_state_dict(state_dict)
    gc.collect()
    torch.cuda.empty_cache()
