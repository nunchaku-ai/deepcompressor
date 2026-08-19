# -*- coding: utf-8 -*-
"""Diffusion smooth quantization module."""

import typing as tp
from dataclasses import dataclass, field
from itertools import accumulate

import torch
import torch.nn as nn
from tqdm import tqdm

from deepcompressor.calib.rotate import settle_input_hook_order
from deepcompressor.calib.smooth import ActivationSmoother, smooth_linear_modules
from deepcompressor.data.cache import IOTensorsCache, TensorsCache
from deepcompressor.quantizer import Quantizer
from deepcompressor.utils import tools

from ..nn.grouping import EvalTarget, ProjectionGroup, iter_projection_groups, unite_shared_inputs
from ..nn.struct import (
    DiffusionBlockStruct,
    DiffusionModelStruct,
    DiffusionModuleStruct,
)
from .config import DiffusionQuantConfig
from .layer_visit import build_apply_residency, iter_layer_activations
from .stage_checkpoint import StageCheckpoint
from .utils import get_needs_inputs_fn

__all__ = ["apply_diffusion_smooth_runtime", "smooth_diffusion"]


@dataclass
class SmoothTask:
    """One smoothing scale, and everything that has to answer with it."""

    groups: list[ProjectionGroup]
    """The input groups the scale covers. The first of them names it."""
    absorbers: list[nn.Module] = field(default_factory=list)
    """The modules the scale is divided out of, leaving nothing to do at inference time."""


def _needs_smoothing(config: DiffusionQuantConfig, module_key: str) -> bool:
    """Whether a module key is quantized at all, and asked to be smoothed."""
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    return needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key)


def _weight_config(config: DiffusionQuantConfig, module_key: str):
    """The weight configuration a module key is quantized under."""
    if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
        return config.extra_wgts
    return config.wgts


def _can_absorb(module: nn.Module, channels: int) -> bool:
    """Whether a scale over `channels` input channels can be divided out of this module.

    Dividing means dividing the module's output rows, so the rows have to be the channels: a
    norm that takes its shift from elsewhere has no rows of its own, a projection that also
    produces queries and keys has more rows than the channels it feeds.
    """
    weight = getattr(module, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.shape[0] == channels


def _absorbers(group: ProjectionGroup, config: DiffusionQuantConfig) -> list[nn.Module]:
    """The modules a group's scale can be divided out of, instead of hooked onto its input."""
    if not config.smooth.proj.fuse_when_possible:
        return []
    ask = getattr(group.parent, "scale_absorbers", None)
    absorbers = ask(group.field_name) if ask is not None else []
    channels = group.module.weight.shape[1]
    if not absorbers or not all(_can_absorb(module, channels) for module in absorbers):
        # Dividing out is all or nothing: a channel that only some of the modules writing it
        # divide the scale out of is not scaled at all.
        return []
    return list(absorbers)


def _shared_eval_target(groups: list[ProjectionGroup], layer_kwargs: dict[str, tp.Any]) -> EvalTarget:
    """What to replay to measure the error of a scale that covers several inputs.

    A struct that has two inputs share a scale is the only one that can say how to run both at
    once; without an answer the first group's replay has to do.
    """
    head = groups[0]
    if len(groups) == 1 or any(group.parent is not head.parent for group in groups):
        return head.eval
    ask = getattr(head.parent, "shared_eval_target", None)
    plan = ask([group.field_name for group in groups], layer_kwargs) if ask is not None else None
    if plan is None:
        return head.eval
    return EvalTarget.resolve(
        plan, group_input_cache_name=head.input_cache_name, member_names=head.module_names
    )


def _scale_splits(groups: list[ProjectionGroup]) -> list[int]:
    """The member indices at which a new group starts, the first excluded."""
    spans = tuple(span for group in groups for span in group.spans)
    return list(accumulate(spans[:-1]))


def _cached_inputs(layer_cache: dict[str, IOTensorsCache], name: str) -> TensorsCache | None:
    return layer_cache[name].inputs if layer_cache else None


def plan_diffusion_smoothing(
    layer: DiffusionBlockStruct | DiffusionModuleStruct,
    config: DiffusionQuantConfig,
    layer_kwargs: dict[str, tp.Any] | None = None,
) -> list[SmoothTask]:
    """Plan one scale per input tensor of a layer, or per set of tensors that must share one.

    A scale belongs to an input tensor, which is what the grouping says. Where the scale is
    divided out is what makes two tensors share one: attention mixes its streams, so a scale
    divided out of the values it reads is answered by every output projection reading them.
    """
    tasks: list[SmoothTask] = []
    owners: dict[int, SmoothTask] = {}
    for group in unite_shared_inputs(iter_projection_groups(layer, layer_kwargs=layer_kwargs or {})):
        absorbers = _absorbers(group, config)
        shared = next((owners[id(module)] for module in absorbers if id(module) in owners), None)
        if shared is not None:
            shared.groups.append(group)
            continue
        tasks.append(SmoothTask(groups=[group], absorbers=absorbers))
        owners.update({id(module): tasks[-1] for module in absorbers})
    return tasks


@torch.inference_mode()
def smooth_diffusion_task(
    task: SmoothTask,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    layer_cache: dict[str, IOTensorsCache] | None = None,
    layer_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Search one smoothing scale and hand it to everything that answers with it."""
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    groups = [group for group in task.groups if _needs_smoothing(config, group.key)]
    if not groups:
        for group in task.groups:
            logger.debug("- Skipping %s", group.name)
        return smooth_cache
    for group in groups:
        if not isinstance(group.module, (nn.Linear, nn.Conv2d)):
            raise NotImplementedError(f"Module {group.name} is not supported for smoothing")
    head = groups[0]
    module_key, cache_key = head.key, head.name
    logger.debug("- %s", " + ".join(group.name for group in groups))
    modules = [module for group in groups for module in group.modules]
    # A group whose own key is not smoothed still reads the scaled input, so its weights have to
    # answer with the scale even though they did not shape it.
    extra_modules = [module for group in task.groups if group not in groups for module in group.modules]
    eval_target = _shared_eval_target(groups, layer_kwargs or {})
    scale = smooth_linear_modules(
        task.absorbers or None,
        modules,
        scale=smooth_cache.get(cache_key, None),
        config=config.smooth.proj,
        weight_quantizer=Quantizer(_weight_config(config, module_key), key=module_key, low_rank=config.wgts.low_rank),
        input_quantizer=Quantizer(
            config.unsigned_ipts if getattr(head.module, "unsigned", False) else config.ipts,
            channels_dim=head.channels_dim,
            key=module_key,
        ),
        inputs=_cached_inputs(layer_cache, head.input_cache_name),
        eval_inputs=_cached_inputs(layer_cache, eval_target.cache_name),
        eval_module=eval_target.module,
        eval_kwargs=eval_target.kwargs,
        splits=_scale_splits(groups) or None,
        extra_modules=extra_modules or None,
        develop_dtype=config.develop_dtype,
    )
    for group in task.groups:
        # Every group records the scale under its own name, so that whoever reads a module's scale
        # later - the exporter, the LoRA fuser - never has to know which group shaped it.
        smooth_cache[group.name] = scale
        for module in group.modules:
            module.in_smooth_cache_key = group.name
    if task.absorbers:
        for absorber in task.absorbers:
            absorber.out_smooth_cache_key = cache_key
    else:
        ActivationSmoother(scale, channels_dim=head.channels_dim).as_hook().register(modules)
        for module in modules:
            settle_input_hook_order(module)
    return smooth_cache


def _check_fuse_setting(config: DiffusionQuantConfig, smooth_cache: dict[str, torch.Tensor]) -> None:
    """Refuse a smooth cache written under a different fuse setting -- as an error, not an
    assert, because a cache mismatch is an input problem and must not vanish under -O."""
    cached = smooth_cache.get("proj.fuse_when_possible", True)
    if cached != config.smooth.proj.fuse_when_possible:
        raise ValueError(
            f"the smooth cache was written with proj.fuse_when_possible={cached}, but this run "
            f"sets {config.smooth.proj.fuse_when_possible}; the scales are not interchangeable. "
            "Recalibrate, or match the setting."
        )


def _apply_smooth_task_runtime(
    task: SmoothTask,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
) -> None:
    """Install one task's runtime state from a cached scale: the mirror of
    `smooth_diffusion_task` with the weight math removed."""
    groups = [group for group in task.groups if _needs_smoothing(config, group.key)]
    if not groups:
        return
    head = groups[0]
    cache_key = head.name
    scale = smooth_cache.get(cache_key)
    if scale is None:
        raise KeyError(f"the smooth cache has no scale for {cache_key}")
    scale = scale.to(device="cpu")
    for group in task.groups:
        smooth_cache[group.name] = scale
        for module in group.modules:
            module.in_smooth_cache_key = group.name
    if task.absorbers:
        for absorber in task.absorbers:
            absorber.out_smooth_cache_key = cache_key
    else:
        modules = [module for group in groups for module in group.modules]
        ActivationSmoother(scale, channels_dim=head.channels_dim).as_hook().register(modules)
        for module in modules:
            settle_input_hook_order(module)


@torch.inference_mode()
def apply_diffusion_smooth_runtime(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
) -> None:
    """Install smoothing's runtime state from a saved cache, leaving weights untouched.

    Smoothing folds W*s into the weights and installs the x/s half as hooks and
    attributes; only the weights reach the state dict. Rebuilding a saved model used to
    re-run the full application and rely on a later `load_state_dict` to overwrite the
    re-folded weights -- ordering magic that produced pure noise when violated. This is
    the other half on its own: rebuild = load the weight state dict +
    `apply_diffusion_smooth_runtime` + `apply_diffusion_rotation_runtime` +
    `apply_diffusion_branch_runtime`, in any order.
    """
    if config.smooth.enabled_attn:
        raise NotImplementedError("Smoothing the attention scores is not implemented yet")
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    assert smooth_cache, "an empty smooth cache cannot be applied"
    if config.smooth.enabled_proj:
        _check_fuse_setting(config, smooth_cache)
    for layer in model.block_structs:
        for task in plan_diffusion_smoothing(layer, config):
            _apply_smooth_task_runtime(task, config, smooth_cache)


@torch.inference_mode()
def smooth_diffusion_layer(
    layer: DiffusionBlockStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    layer_cache: dict[str, IOTensorsCache] | None = None,
    layer_kwargs: dict[str, tp.Any] | None = None,
) -> None:
    """Smooth a single diffusion model block.

    Args:
        layer (`DiffusionBlockStruct`):
            The diffusion block.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        smooth_cache (`dict[str, torch.Tensor]`):
            The smoothing scales cache.
        layer_cache (`dict[str, IOTensorsCache]`, *optional*):
            The layer cache.
        layer_kwargs (`dict[str, tp.Any]`, *optional*):
            The layer keyword arguments.
    """
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    logger.debug("- Smoothing Diffusion Block %s", layer.name)
    tools.logging.Formatter.indent_inc()
    for task in plan_diffusion_smoothing(layer, config, layer_kwargs):
        smooth_diffusion_task(
            task=task,
            config=config,
            smooth_cache=smooth_cache,
            layer_cache=layer_cache or {},
            layer_kwargs=layer_kwargs or {},
        )
    tools.logging.Formatter.indent_dec()


@torch.inference_mode()
def smooth_diffusion(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor] | None = None,
    checkpoint: "StageCheckpoint | None" = None,
) -> dict[str, torch.Tensor]:
    """Smooth the diffusion model.

    Args:
        model (`nn.Module` or `DiffusionModelStruct`):
            The diffusion model.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        smooth_cache (`dict[str, torch.Tensor]`, *optional*):
            The smoothing scales cache.

    Returns:
        `dict[str, torch.Tensor]`:
            The smoothing scales cache.
    """
    if config.smooth.enabled_attn:
        raise NotImplementedError("Smoothing the attention scores is not implemented yet")
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    smooth_cache = smooth_cache or {}
    # A checkpoint covering every block is a complete cache, and the pass takes the same path it
    # takes for one loaded from anywhere else.
    if checkpoint is not None and not smooth_cache and len(checkpoint.completed) >= model.num_blocks:
        smooth_cache.update(checkpoint.load_all())
        if config.smooth.enabled_proj:
            # Restored here because it belongs to the stage rather than to any block: it is
            # written once at the end of the pass, so no block's record contains it and a cache
            # rebuilt from the blocks alone would be missing it. What it guards against -- a
            # cache built under a different setting -- the checkpoint's fingerprint already
            # refuses, and over the whole configuration rather than this one flag.
            smooth_cache.setdefault("proj.fuse_when_possible", config.smooth.proj.fuse_when_possible)
    if config.smooth.enabled_proj and smooth_cache:
        _check_fuse_setting(config, smooth_cache)
    if not smooth_cache:
        if checkpoint is not None and checkpoint.completed:
            tools.logging.getLogger(__name__).info(
                "- Resuming after %d block(s) already smoothed", len(checkpoint.completed)
            )
        with tools.logging.redirect_tqdm():
            for name, (layer, layer_cache, layer_kwargs) in tqdm(
                iter_layer_activations(
                    model,
                    config,
                    needs_inputs_fn=get_needs_inputs_fn(model, config),
                    skip_pre_modules=True,
                    skip_post_modules=True,
                    cache_prefix="smooth",
                ),
                desc="smoothing",
                leave=False,
                total=model.num_blocks,
                dynamic_ncols=True,
            ):
                if checkpoint is not None and checkpoint.has(name):
                    # Already searched. The scale still has to be divided out of this block, or
                    # the blocks after it are smoothed against activations it never produced.
                    smooth_cache.update(checkpoint.load(name))
                    smooth_diffusion_layer(
                        layer=layer, config=config, smooth_cache=smooth_cache, layer_kwargs=layer_kwargs
                    )
                    continue
                known = set(smooth_cache)
                smooth_diffusion_layer(
                    layer=layer,
                    config=config,
                    smooth_cache=smooth_cache,
                    layer_cache=layer_cache,
                    layer_kwargs=layer_kwargs,
                )
                if checkpoint is not None:
                    checkpoint.record(
                        name, {key: value for key, value in smooth_cache.items() if key not in known}
                    )
    else:
        residency = build_apply_residency(config)
        for layer in model.block_structs:
            with residency.held(layer.module):
                smooth_diffusion_layer(layer=layer, config=config, smooth_cache=smooth_cache)
    if config.smooth.enabled_proj:
        smooth_cache.setdefault("proj.fuse_when_possible", config.smooth.proj.fuse_when_possible)
    return smooth_cache
