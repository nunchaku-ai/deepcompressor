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
from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import DistributedRuntime, get_distributed_runtime

from ..nn.struct import (
    DiffusionAttentionStruct,
    DiffusionBlockStruct,
    DiffusionModelStruct,
    DiffusionModuleStruct,
)
from .config import DiffusionQuantConfig
from .lowrank import build_low_rank_branch_tasks, execute_low_rank_branch_tasks
from .quantizer import DiffusionActivationQuantizer, DiffusionWeightQuantizer
from .sharding import gptq_task_parallel_enabled, iter_layer_activations
from .utils import get_input_cache_name, get_needs_inputs_fn, wrap_joint_attn

__all__ = ["quantize_diffusion_weights", "load_diffusion_weights_state_dict"]


def _get_input_cache_name(module_name: str, parent: DiffusionModuleStruct, field_name: str) -> str:
    """Return the cached module name for projections that share an input."""
    return get_input_cache_name(module_name, parent, field_name)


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
    if config.wgts.low_rank.task_parallel:
        execute_low_rank_branch_tasks(
            build_low_rank_branch_tasks(layer, config, layer_kwargs),
            config,
            branch_state_dict,
            layer_cache,
            task_parallel=True,
        )
        return
    for module_key, module_name, module, parent, field_name in layer.named_key_modules():
        input_cache_name = _get_input_cache_name(module_name, parent, field_name)
        modules, module_names = [module], [module_name]
        if not config.wgts.low_rank.exclusive:
            if field_name.endswith(("q_proj", "k_proj", "v_proj")):
                assert isinstance(parent, DiffusionAttentionStruct)
                if parent.is_self_attn():
                    if field_name == "q_proj":
                        modules, module_names = parent.qkv_proj, parent.qkv_proj_names
                    else:
                        continue
                elif parent.is_cross_attn():
                    # For split-kv-input attention: Q uses hidden_states, K/V use encoder_hidden_states
                    # Q should be handled separately, K/V should be grouped together
                    if parent.has_separate_kv_group():
                        if field_name == "q_proj":
                            # Q proj handles hidden_states input, process alone
                            pass  # modules = [module], module_names = [module_name]
                        elif field_name == "k_proj":
                            # K/V share encoder_hidden_states input, group them together
                            modules = [parent.k_proj, parent.v_proj]
                            module_names = [parent.k_proj_name, parent.v_proj_name]
                        elif field_name == "v_proj":
                            # Skip v since it's handled with k
                            continue
                        else:
                            continue
                    else:
                        # Standard cross-attention handling
                        if field_name == "add_k_proj":
                            modules.append(parent.add_v_proj)
                            module_names.append(parent.add_v_proj_name)
                        elif field_name != "q_proj":
                            continue
                else:
                    assert parent.is_joint_attn()
                    if field_name == "q_proj":
                        # For split-kv-input attention, qkv_proj is empty (different input sources)
                        # In this case, just process q_proj individually
                        if len(parent.qkv_proj) == 0:
                            # split-kv-input attention: keep q_proj alone
                            pass  # modules and module_names already set to [module], [module_name]
                        else:
                            # Standard joint attention: group qkv together
                            modules, module_names = parent.qkv_proj, parent.qkv_proj_names
                    elif field_name == "add_k_proj" or field_name == "internal_add_k_proj":
                        # Handle both standard add_k_proj and the struct's internal_add_k_proj
                        modules, module_names = parent.add_qkv_proj, parent.add_qkv_proj_names
                    elif field_name == "k_proj":
                        # For split-kv-input attention, k/v should be grouped together
                        # Check for separate k/v handling
                        if len(parent.qkv_proj) == 0 and parent.k_proj is not None and parent.v_proj is not None:
                            # split-kv-input attention: group k and v together
                            modules = [parent.k_proj, parent.v_proj]
                            module_names = [parent.k_proj_name, parent.v_proj_name]
                        else:
                            continue
                    elif field_name == "v_proj":
                        # Skip v_proj if we already handled it with k_proj
                        continue
                    else:
                        continue
        if field_name.endswith(("q_proj", "k_proj")):
            assert isinstance(parent, DiffusionAttentionStruct)
            if parent.processor_owned_projections:
                eval_module, eval_name, eval_kwargs = module, input_cache_name, None
            elif parent.parent.parallel and parent.idx == 0:
                eval_module = parent.parent.module
                eval_name = parent.parent.name
                eval_kwargs = layer_kwargs
            else:
                eval_module = parent.module
                eval_name = parent.name
                eval_kwargs = parent.filter_kwargs(layer_kwargs)
            if (
                not parent.processor_owned_projections
                and parent.is_joint_attn()
                and "add_" in field_name
            ):
                eval_module = wrap_joint_attn(eval_module, indexes=1)
        else:
            eval_module, eval_name, eval_kwargs = module, module_name, None
        if isinstance(modules[0], nn.Linear):
            assert all(isinstance(m, nn.Linear) for m in modules)
            channels_dim = -1
        else:
            assert all(isinstance(m, nn.Conv2d) for m in modules)
            channels_dim = 1
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
        if quantizer.is_enabled() and quantizer.is_enabled_low_rank():
            if isinstance(module, nn.Conv2d):
                assert module.weight.shape[2:].numel()
            else:
                assert isinstance(module, nn.Linear)
            if module_name not in branch_state_dict:
                logger.debug("- Calibrating low-rank branch for %s", ", ".join(module_names))
                tools.logging.Formatter.indent_inc()
                branch_state_dict[module_name] = quantizer.calibrate_low_rank(
                    input_quantizer=DiffusionActivationQuantizer(
                        config.ipts, key=module_key, channels_dim=channels_dim
                    ),
                    modules=modules,
                    inputs=layer_cache[input_cache_name].inputs if layer_cache else None,
                    eval_inputs=layer_cache[
                        _get_input_cache_name(eval_name, parent, field_name)
                    ].inputs if layer_cache else None,
                    eval_module=eval_module,
                    eval_kwargs=eval_kwargs,
                ).state_dict()
                tools.logging.Formatter.indent_dec()
                gc.collect()
                torch.cuda.empty_cache()
            shared_branch = LowRankBranch(
                in_features=module.weight.shape[1],
                out_features=sum(m.weight.shape[0] for m in modules),
                rank=config.wgts.low_rank.rank,
            )
            shared_branch.to(device=module.weight.device, dtype=module.weight.dtype)
            shared_branch.load_state_dict(branch_state_dict[module_name])
            logger.debug("  + Adding low-rank branches to %s", ", ".join(module_names))
            if len(modules) > 1:
                oc_idx = 0
                for module in modules:
                    branch = LowRankBranch(
                        in_features=module.weight.shape[1],
                        out_features=module.weight.shape[0],
                        rank=config.wgts.low_rank.rank,
                    )
                    branch.a = shared_branch.a
                    branch.b.to(dtype=module.weight.dtype, device=module.weight.device)
                    branch.b.weight.copy_(shared_branch.b.weight[oc_idx : oc_idx + module.weight.shape[0]])
                    oc_idx += module.weight.shape[0]
                    module.weight.data.sub_(branch.get_effective_weight().view(module.weight.data.shape))
                    branch.as_hook().register(module)
            else:
                module.weight.data.sub_(shared_branch.get_effective_weight().view(module.weight.data.shape))
                shared_branch.as_hook().register(module)
            del shared_branch
            gc.collect()
            torch.cuda.empty_cache()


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
    for module_key, module_name, module, parent, field_name in layer.named_key_modules():
        input_cache_name = _get_input_cache_name(module_name, parent, field_name)
        if field_name.endswith(("q_proj", "k_proj")):
            assert isinstance(parent, DiffusionAttentionStruct)
            if parent.processor_owned_projections:
                eval_module, eval_name, eval_kwargs = module, input_cache_name, None
            elif parent.parent.parallel and parent.idx == 0:
                eval_module = parent.parent.module
                eval_name = parent.parent.name
                eval_kwargs = layer_kwargs
            else:
                eval_module = parent.module
                eval_name = parent.name
                eval_kwargs = parent.filter_kwargs(layer_kwargs)
            if (
                not parent.processor_owned_projections
                and parent.is_joint_attn()
                and "add_" in field_name
            ):
                eval_module = wrap_joint_attn(eval_module, indexes=1)
        else:
            eval_module, eval_name, eval_kwargs = module, module_name, None
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
        if quantizer.is_enabled():
            if module_name not in quantizer_state_dict:
                logger.debug("- Calibrating %s.weight quantizer", module_name)
                quantizer.calibrate_dynamic_range(
                    module=module,
                    inputs=layer_cache[input_cache_name].inputs if layer_cache else None,
                    eval_inputs=layer_cache[
                        _get_input_cache_name(eval_name, parent, field_name)
                    ].inputs if layer_cache else None,
                    eval_module=eval_module,
                    eval_kwargs=eval_kwargs,
                )
                quantizer_state_dict[module_name] = quantizer.state_dict()
                gc.collect()
                torch.cuda.empty_cache()
            else:
                logger.debug("- Loading %s.weight quantizer", module_name)
        else:
            logger.debug("- Skipping %s.weight", module_name)
            if module_name in quantizer_state_dict:
                quantizer_state_dict.pop(module_name)
    tools.logging.Formatter.indent_dec()


def _quantize_key_module_weight(
    task: tuple,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    layer_cache: dict[str, IOTensorsCache],
    return_with_quant: bool,
):
    """Quantize one key module's weight without touching the module."""
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    module_key, module_name, module, parent, field_name = task
    logger.debug("- Quantizing %s.weight", module_name)
    config_wgts = config.wgts
    if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
        config_wgts = config.extra_wgts
    logger.debug("  + quant_dtype: %s", str(config_wgts.dtype))
    logger.debug("  + group_shape: %s", str(config_wgts.group_shapes))
    logger.debug("  + scale_dtype: %s", str(config_wgts.scale_dtypes))
    quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
    quantizer.load_state_dict(quantizer_state_dict[module_name], device=module.weight.device)
    return quantizer.quantize(
        module.weight.data,
        inputs=layer_cache[
            _get_input_cache_name(module_name, parent, field_name)
        ].inputs.front() if layer_cache else None,
        return_with_dequant=True,
        return_with_quant=return_with_quant,
    )


def _apply_quantized_weight(
    task: tuple,
    config: DiffusionQuantConfig,
    qweight: torch.Tensor,
) -> None:
    """Install a quantized weight, keeping the compensating low-rank branch if configured."""
    module_key, module_name, module, _, _ = task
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


def _quantize_block_weights_across_ranks(
    name: str,
    tasks: list[tuple],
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
    layout = [(task[1], task[2].weight.device.type) for task in tasks]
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

    owners = greedy_task_assignments([task[2].weight.numel() for task in tasks], dist.world_size)
    owner_by_index = {index: assignment.rank for assignment in owners for index in assignment.indexes}
    local_results = {
        index: _quantize_key_module_weight(tasks[index], config, quantizer_state_dict, layer_cache, collect_scales)
        for index in owners[dist.rank].indexes
    }
    gc.collect()
    torch.cuda.empty_cache()

    local_scales: dict[str, torch.Tensor | float | None] = {}
    for index, task in enumerate(tasks):
        module = task[2]
        result = local_results.pop(index, None)
        if result is None:
            qweight = torch.empty_like(module.weight.data, memory_format=torch.contiguous_format)
        else:
            qweight = result.data.contiguous()
            if qweight.shape != module.weight.shape or qweight.dtype != module.weight.dtype:
                raise RuntimeError(
                    f"Quantized weight for {task[1]} is {tuple(qweight.shape)} {qweight.dtype}, "
                    f"but the module holds {tuple(module.weight.shape)} {module.weight.dtype}; "
                    "task parallelism cannot republish it."
                )
            if collect_scales:
                local_scales.update(_collect_scale_state_dict(f"{task[1]}.weight", config, result))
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
    tasks = [task for task in layer.named_key_modules() if task[1] in quantizer_state_dict]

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
                scale_state_dict.update(_collect_scale_state_dict(f"{task[1]}.weight", config, result))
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
