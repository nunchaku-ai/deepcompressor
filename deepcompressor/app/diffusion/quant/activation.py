# -*- coding: utf-8 -*-
"""Diffusion model activation quantization calibration module."""

import gc
import typing as tp

import torch
import torch.nn as nn
from tqdm import tqdm

from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.data.common import TensorType
from deepcompressor.utils import tools

from ..nn.grouping import ProjectionGroup, iter_projection_groups, unite_shared_inputs
from ..nn.struct import (
    DiffusionBlockStruct,
    DiffusionModelStruct,
    DiffusionModuleStruct,
)
from .config import DiffusionQuantConfig
from .memory import get_orig_weight, release_layer_orig_weights
from .quantizer import DiffusionActivationQuantizer
from .layer_visit import iter_layer_activations
from .utils import get_needs_inputs_fn, num_visited_layers

__all__ = ["quantize_diffusion_activations"]


@torch.inference_mode()
def quantize_diffusion_block_activations(  # noqa: C901
    layer: DiffusionBlockStruct | DiffusionModuleStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]],
    layer_cache: dict[str, IOTensorsCache] | None = None,
    layer_kwargs: dict[str, tp.Any] | None = None,
    orig_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, DiffusionActivationQuantizer]:
    """Quantize the activations of a diffusion model block.

    Args:
        layer (`DiffusionBlockStruct` or `DiffusionModuleStruct`):
            The diffusion model block.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        quantizer_state_dict (`dict[str, dict[str, torch.Tensor | float | None]]`):
            The activation quantizers state dict cache.
        layer_cache (`dict[str, IOTensorsCache]`, *optional*):
            The layer cache.
        layer_kwargs (`dict[str, Any]`, *optional*):
            The layer keyword arguments.
        orig_state_dict (`dict[str, torch.Tensor]`, *optional*):
            The original state dictionary.

    Returns:
        `dict[str, DiffusionActivationQuantizer]`:
            The activation quantizers.
    """
    logger = tools.logging.getLogger(f"{__name__}.ActivationQuant")
    logger.debug("- Quantizing layer %s", layer.name)
    layer_cache = layer_cache or {}
    layer_kwargs = layer_kwargs or {}
    orig_state_dict = orig_state_dict or {}
    quantizers: dict[str, DiffusionActivationQuantizer] = {}
    tools.logging.Formatter.indent_inc()
    # One input tensor gets one quantizer, so the modules reading it are calibrated together.
    for group in unite_shared_inputs(iter_projection_groups(layer, layer_kwargs=layer_kwargs)):
        modules, module_names = group.modules, group.module_names
        cache_keys = [f"{name}.input" for name in module_names]
        quantizer = DiffusionActivationQuantizer(
            config.unsigned_ipts if getattr(modules[0], "unsigned", False) else config.ipts,
            channels_dim=group.channels_dim,
            develop_dtype=config.develop_dtype,
            key=group.key,
            tensor_type=TensorType.Inputs,
        )
        if not quantizer.is_enabled():
            del quantizer
            continue
        if cache_keys[0] in quantizer_state_dict:
            quantizer.load_state_dict(quantizer_state_dict[cache_keys[0]], device=modules[0].weight.device)
        else:
            logger.debug("- Calibrating %s", ", ".join(cache_keys))
            quantizer.calibrate_dynamic_range(
                modules=list(modules),
                activations=layer_cache.get(group.input_cache_name, IOTensorsCache()).inputs,
                eval_module=group.eval_module,
                eval_inputs=layer_cache[group.eval_cache_name].inputs if layer_cache else None,
                eval_kwargs=group.eval_kwargs,
                orig_weights=_collect_orig_weights(group, orig_state_dict),
            )
            quantizer_state_dict[cache_keys[0]] = quantizer.state_dict()
            gc.collect()
            torch.cuda.empty_cache()
        for cache_key in cache_keys:
            quantizers[cache_key] = quantizer
        del quantizer
    tools.logging.Formatter.indent_dec()
    return quantizers


def _collect_orig_weights(
    group: ProjectionGroup, orig_state_dict: dict[str, torch.Tensor]
) -> list[tuple[nn.Parameter, torch.Tensor]] | None:
    """Collect the original weights the calibration has to restore to get a clean reference.

    The group's own weights come first, followed by everything else the replayed module runs.
    """
    if not orig_state_dict:
        return None
    orig_weights = [
        get_orig_weight(orig_state_dict, name, module)
        for name, module in zip(group.module_names, group.modules, strict=True)
    ]
    scope = group.eval.scope
    if scope is not None:
        members = set(group.module_names)
        orig_weights.extend(
            get_orig_weight(orig_state_dict, name, module)
            for _, name, module, _, _ in scope.named_key_modules()
            if name not in members
        )
    return orig_weights


@torch.inference_mode()
def quantize_diffusion_activations(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    quantizer_state_dict: dict[str, dict[str, torch.Tensor | float | None]] | None = None,
    orig_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, dict[str, torch.Tensor | float | None]]:
    """Quantize the activations of a diffusion model.

    Args:
        model (`nn.Module` or `DiffusionModelStruct`):
            The diffusion model.
        config (`DiffusionQuantConfig`):
            The quantization configuration.
        quantizer_state_dict (`dict[str, dict[str, torch.Tensor | float | None]]`, *optional*, defaults to `None`):
            The activation quantizers state dict cache.
        orig_state_dict (`dict[str, torch.Tensor]`, *optional*, defaults to `None`):
            The original state dictionary.

    Returns:
        `dict[str, dict[str, torch.Tensor | float | None]]`:
            The activation quantizers state dict cache.
    """
    logger = tools.logging.getLogger(f"{__name__}.ActivationQuant")
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    quantizer_state_dict = quantizer_state_dict or {}
    quantizers: dict[str, DiffusionActivationQuantizer] = {}
    skip_pre_modules = all(key in config.ipts.skips for key in model.get_prev_module_keys())
    skip_post_modules = all(key in config.ipts.skips for key in model.get_post_module_keys())
    if not quantizer_state_dict and config.needs_acts_quantizer_cache:
        with tools.logging.redirect_tqdm():
            for _, (layer, layer_cache, layer_kwargs) in tqdm(
                iter_layer_activations(
                    model,
                    config,
                    needs_inputs_fn=get_needs_inputs_fn(model, config=config),
                    # No module output is cached for diffusion models; the output quantizers
                    # calibrate from the inputs of the modules that read them.
                    skip_pre_modules=skip_pre_modules,
                    skip_post_modules=skip_post_modules,
                    cache_prefix="acts",
                ),
                desc="quantizing activations",
                leave=False,
                total=num_visited_layers(model, skip_pre_modules=skip_pre_modules, skip_post_modules=skip_post_modules),
                dynamic_ncols=True,
            ):
                block_quantizers = quantize_diffusion_block_activations(
                    layer=layer,
                    config=config,
                    quantizer_state_dict=quantizer_state_dict,
                    layer_cache=layer_cache,
                    layer_kwargs=layer_kwargs,
                    orig_state_dict=orig_state_dict,
                )
                if orig_state_dict:
                    release_layer_orig_weights(orig_state_dict, layer)
                quantizers.update(block_quantizers)
    else:
        for _, layer in model.get_named_layers(
            skip_pre_modules=skip_pre_modules, skip_post_modules=skip_post_modules
        ).items():
            block_quantizers = quantize_diffusion_block_activations(
                layer=layer,
                config=config,
                quantizer_state_dict=quantizer_state_dict,
                orig_state_dict=orig_state_dict,
            )
            quantizers.update(block_quantizers)
    for _, module_name, module, _, _ in model.named_key_modules():
        ipts_quantizer = quantizers.get(f"{module_name}.input", None)
        opts_quantizer = quantizers.get(f"{module_name}.output", None)
        needs_quant_ipts = ipts_quantizer is not None and ipts_quantizer.is_enabled()
        needs_quant_opts = opts_quantizer is not None and opts_quantizer.is_enabled()
        if needs_quant_ipts or needs_quant_opts:
            logger.debug(
                "- Quantizing %s (%s)",
                module_name,
                ("inputs" if needs_quant_ipts else "")
                + (" and " if needs_quant_ipts and needs_quant_opts else "")
                + ("outputs" if needs_quant_opts else ""),
            )
            if needs_quant_ipts:
                ipts_quantizer.as_hook(is_output=False).register(module)
            if needs_quant_opts:
                opts_quantizer.as_hook(is_output=True).register(module)
    return quantizer_state_dict
