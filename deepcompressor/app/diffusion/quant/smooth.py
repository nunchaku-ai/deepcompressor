# -*- coding: utf-8 -*-
"""Diffusion smooth quantization module."""

import typing as tp

import torch
import torch.nn as nn
from tqdm import tqdm

from deepcompressor.calib.smooth import ActivationSmoother, smooth_linear_modules
from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.quantizer import Quantizer
from deepcompressor.utils import tools
from deepcompressor.utils.hooks import KeyedInputPackager

from ..nn.struct import (
    DiffusionAttentionStruct,
    DiffusionBlockStruct,
    DiffusionFeedForwardStruct,
    DiffusionModelStruct,
    DiffusionTransformerBlockStruct,
)
from .config import DiffusionQuantConfig
from .sharding import iter_layer_activations
from .utils import get_needs_inputs_fn, wrap_joint_attn

__all__ = ["smooth_diffusion"]


def _fusable_norm(norm: nn.Module | None) -> nn.Module | None:
    """Return the norm a smoothing scale can be folded into, or `None` if it cannot hold one.

    A norm without an affine weight - as used by every block that takes its scale and shift from
    a modulation layer - has nothing to fold the scale into, so the scale has to stay a hook.
    """
    if not isinstance(norm, nn.LayerNorm):
        return None
    return norm if isinstance(norm.weight, torch.Tensor) else None


def _can_absorb_out_scale(v_proj: nn.Module, o_proj: nn.Module) -> bool:
    """Whether an output projection's scale can be folded into this value projection.

    Folding means dividing the value projection's output rows, so the rows have to line up with
    the output projection's input channels. A projection that also produces queries and keys does
    not line up, and neither does one that packs several heads' values for a wider output.
    """
    if not isinstance(getattr(v_proj, "weight", None), torch.Tensor):
        return False
    return v_proj.weight.shape[0] == o_proj.weight.shape[1]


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


@torch.inference_mode()
def smooth_diffusion_attention(
    attn: DiffusionAttentionStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
    block_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    # attention qk
    if config.smooth.enabled_attn:
        logger.debug("- %s.k", attn.name)
        raise NotImplementedError("Not implemented yet")
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_qkv_proj(
    attn: DiffusionAttentionStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
    block_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")

    if attn.has_separate_kv_group():
        # Q reads the main hidden states while K/V read the encoder stream, so the three
        # projections cannot share one smoothing scale.

        # Smooth Q projection separately
        module_key = attn.q_proj_key
        needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
        needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
        if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
            logger.debug("- %s.q_proj (split-kv-input attention)", attn.name)
            prevs = None
            if config.smooth.proj.fuse_when_possible and attn.parent.norm_type.startswith("layer_norm"):
                if not hasattr(attn.parent.module, "pos_embed") or attn.parent.module.pos_embed is None:
                    prevs = _fusable_norm(attn.parent.pre_attn_norms[attn.idx])
            cache_key = attn.q_proj_name
            config_wgts = config.wgts
            if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
                config_wgts = config.extra_wgts
            smooth_cache[cache_key] = smooth_linear_modules(
                prevs,
                [attn.q_proj],
                scale=smooth_cache.get(cache_key, None),
                config=config.smooth.proj,
                weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
                input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
                inputs=block_cache[attn.q_proj_name].inputs if block_cache else None,
                eval_inputs=block_cache[attn.q_proj_name].inputs if block_cache else None,
                eval_module=attn.q_proj,
                develop_dtype=config.develop_dtype,
            )
            if prevs is None:
                ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(attn.q_proj)
            attn.q_proj.in_smooth_cache_key = cache_key

        # Smooth K/V projections together (from encoder_hidden_states)
        module_key = attn.kv_proj_key
        needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
        needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
        if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
            logger.debug("- %s.kv_proj (split-kv-input attention)", attn.name)
            # K/V come from encoder_hidden_states, use k_proj's input cache
            cache_key = attn.k_proj_name
            config_wgts = config.wgts
            if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
                config_wgts = config.extra_wgts
            smooth_cache[cache_key] = smooth_linear_modules(
                None,  # No prevs for encoder_hidden_states
                [attn.k_proj, attn.v_proj],
                scale=smooth_cache.get(cache_key, None),
                config=config.smooth.proj,
                weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
                input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
                inputs=block_cache[attn.k_proj_name].inputs if block_cache else None,
                eval_inputs=block_cache[attn.k_proj_name].inputs if block_cache else None,
                eval_module=attn.k_proj,
                develop_dtype=config.develop_dtype,
            )
            # Register hook to smooth K/V inputs
            ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register([attn.k_proj, attn.v_proj])
            attn.k_proj.in_smooth_cache_key = cache_key
            attn.v_proj.in_smooth_cache_key = cache_key

        # add_K/add_V are handled by the existing add_qkv_proj logic below
    else:
        # Standard qkv projection handling (for shared-input attention or self-attention)
        module_key = attn.qkv_proj_key
        needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
        needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
        if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
            logger.debug("- %s.qkv_proj", attn.name)
            prevs = None
            if config.smooth.proj.fuse_when_possible and attn.parent.norm_type.startswith("layer_norm"):
                if not hasattr(attn.parent.module, "pos_embed") or attn.parent.module.pos_embed is None:
                    prevs = _fusable_norm(attn.parent.pre_attn_norms[attn.idx])
            cache_key = attn.q_proj_name
            config_wgts = config.wgts
            if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
                config_wgts = config.extra_wgts
            standalone_projections = attn.processor_owned_projections
            smooth_cache[cache_key] = smooth_linear_modules(
                prevs,
                attn.qkv_proj,
                scale=smooth_cache.get(cache_key, None),
                config=config.smooth.proj,
                weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
                input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
                inputs=block_cache[attn.q_proj_name].inputs if block_cache else None,
                eval_inputs=block_cache[cache_key].inputs if block_cache and standalone_projections else (
                    block_cache[attn.name].inputs if block_cache else None
                ),
                eval_module=attn.q_proj if standalone_projections else attn,
                eval_kwargs=None if standalone_projections else attn.filter_kwargs(block_kwargs),
                develop_dtype=config.develop_dtype,
            )
            if prevs is None:
                # we need to register forward pre hook to smooth inputs
                group_norm = getattr(attn.module, "group_norm", None)
                spatial_norm = getattr(attn.module, "spatial_norm", None)
                if standalone_projections:
                    ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(attn.qkv_proj)
                elif group_norm is None and spatial_norm is None:
                    ActivationSmoother(
                        smooth_cache[cache_key],
                        channels_dim=-1,
                        input_packager=KeyedInputPackager(attn.module, [0]),
                    ).as_hook().register(attn.module)
                else:
                    ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(attn.qkv_proj)
            for m in attn.qkv_proj:
                m.in_smooth_cache_key = cache_key
    # endregion
    if attn.is_self_attn():
        return smooth_cache
    # region additional qkv projection
    module_key = attn.add_qkv_proj_key
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    needs_quant = needs_quant and attn.add_k_proj is not None
    if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
        logger.debug("- %s add_qkv_proj", attn.name)
        prevs = None
        if config.smooth.proj.fuse_when_possible:
            prevs = _fusable_norm(attn.parent.pre_attn_add_norms[attn.idx])
        cache_key = attn.add_k_proj_name
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        standalone_projections = attn.processor_owned_projections
        smooth_cache[cache_key] = smooth_linear_modules(
            prevs,
            attn.add_qkv_proj,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
            input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
            inputs=block_cache[attn.add_k_proj_name].inputs if block_cache else None,
            eval_inputs=block_cache[cache_key].inputs if block_cache and standalone_projections else (
                block_cache[attn.name].inputs if block_cache else None
            ),
            eval_module=attn.add_k_proj if standalone_projections else (
                wrap_joint_attn(attn, indexes=1) if attn.is_joint_attn() else attn
            ),
            eval_kwargs=None if standalone_projections else attn.filter_kwargs(block_kwargs),
            develop_dtype=config.develop_dtype,
        )
        if prevs is None:
            # we need to register forward pre hook to smooth inputs
            ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(attn.add_qkv_proj)
        for m in attn.add_qkv_proj:
            m.in_smooth_cache_key = cache_key
    # endregion
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_out_proj(
    attn: DiffusionAttentionStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
    block_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    # The last block of a joint model may drop the additional stream's output projection, having no
    # use for the stream it produces.
    has_add_out = attn.is_joint_attn() and attn.add_o_proj is not None
    streams = [(attn.out_proj_key, attn.o_proj_name, attn.o_proj)]
    if has_add_out:
        streams.append((attn.add_out_proj_key, attn.add_o_proj_name, attn.add_o_proj))
    enabled = [stream for stream in streams if _needs_smoothing(config, stream[0])]
    if not enabled:
        return smooth_cache
    # Attention mixes the streams, so every output position combines the values of all of them. A
    # scale folded into the value projections therefore scales every stream, and every output
    # projection has to answer with that one scale.
    values = [v_proj for v_proj in (attn.v_proj, attn.add_v_proj) if v_proj is not None]
    fuse_smooth = not attn.config.linear_attn and config.smooth.proj.fuse_when_possible
    # When the processor owns the projections it is free to reshape the values on the way to the
    # output projection, so a scale divided out here is not one the output projection sees.
    fuse_smooth = fuse_smooth and not attn.processor_owned_projections
    fuse_smooth = fuse_smooth and bool(values)
    fuse_smooth = fuse_smooth and all(_can_absorb_out_scale(v_proj, attn.o_proj) for v_proj in values)
    if fuse_smooth:
        return _smooth_out_proj_into_values(
            attn, config, smooth_cache, streams, enabled, values, block_cache, block_kwargs
        )
    for module_key, cache_key, module in enabled:
        logger.debug("- %s", cache_key)
        smooth_cache[cache_key] = smooth_linear_modules(
            None,
            module,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(
                _weight_config(config, module_key), key=module_key, low_rank=config.wgts.low_rank
            ),
            input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
            inputs=block_cache[cache_key].inputs if block_cache else None,
            eval_inputs=block_cache[cache_key].inputs if block_cache else None,
            eval_module=module,
            develop_dtype=config.develop_dtype,
        )
        ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(module)
        module.in_smooth_cache_key = cache_key
    return smooth_cache


@torch.inference_mode()
def _smooth_out_proj_into_values(
    attn: DiffusionAttentionStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    streams: list[tuple[str, str, nn.Linear]],
    enabled: list[tuple[str, str, nn.Linear]],
    values: list[nn.Linear],
    block_cache: dict[str, IOTensorsCache] | None,
    block_kwargs: dict[str, tp.Any] | None,
) -> dict[str, torch.Tensor]:
    """Smooth every output projection with the one scale the value projections carry for them."""
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    logger.debug("- %s.out_proj (folded into the value projections)", attn.name)
    module_key, cache_key, joint = enabled[0][0], attn.o_proj_name, len(enabled) > 1
    # One scale over several weights would otherwise be searched against one low-rank branch
    # spanning them all, which is not how the branch is built outside of this search.
    exclusive = False
    if config.enabled_wgts and config.wgts.enabled_low_rank:
        exclusive = config.wgts.low_rank.exclusive
        config.wgts.low_rank.exclusive = True
    disabled = [stream[2] for stream in streams if stream not in enabled]
    scale = smooth_linear_modules(
        values,
        [stream[2] for stream in enabled],
        scale=smooth_cache.get(cache_key, None),
        config=config.smooth.proj,
        weight_quantizer=Quantizer(_weight_config(config, module_key), key=module_key, low_rank=config.wgts.low_rank),
        input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
        inputs=block_cache[enabled[0][1]].inputs if block_cache else None,
        eval_inputs=(block_cache[attn.name if joint else enabled[0][1]].inputs if block_cache else None),
        eval_module=wrap_joint_attn(attn, indexes=(0, 1)) if joint else enabled[0][2],
        eval_kwargs=attn.filter_kwargs(block_kwargs) if joint else None,
        # A stream that is not being smoothed still reads the scaled values, so its weight has to
        # answer with the scale even though it does not shape it.
        extra_modules=disabled or None,
        develop_dtype=config.develop_dtype,
    )
    if config.enabled_wgts and config.wgts.enabled_low_rank:
        config.wgts.low_rank.exclusive = exclusive
    for _, stream_cache_key, module in streams:
        # Every stream records the shared scale under its own name, so that whoever reads a module's
        # scale later - the exporter, the LoRA fuser - never has to know which stream shaped it.
        smooth_cache[stream_cache_key] = scale
        module.in_smooth_cache_key = stream_cache_key
    for v_proj in values:
        v_proj.out_smooth_cache_key = cache_key
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_up_proj(
    pre_ffn_norm: nn.Module,
    ffn: DiffusionFeedForwardStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
) -> dict[str, torch.Tensor]:
    assert len(ffn.up_projs) >= 1
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    # ffn up projection
    module_key = ffn.up_proj_key
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
        logger.debug("- %s.up_proj", ffn.name)
        prevs = None
        if config.smooth.proj.fuse_when_possible and ffn.parent.norm_type in ["ada_norm", "layer_norm"]:
            prevs = _fusable_norm(pre_ffn_norm)
        cache_key = ffn.up_proj_name
        channels_dim = -1 if isinstance(ffn.down_proj, nn.Linear) else 1
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        smooth_cache[cache_key] = smooth_linear_modules(
            prevs,
            ffn.up_projs,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
            input_quantizer=Quantizer(config.ipts, channels_dim=channels_dim, key=module_key),
            inputs=block_cache[ffn.up_proj_name].inputs if block_cache else None,
            eval_inputs=block_cache[ffn.up_proj_name].inputs if block_cache else None,
            # A split fused projection has several Linear children sharing one
            # input.  Evaluating only the first child ignores the other weights;
            # replay the FFN so the output-error objective observes every split.
            eval_module=ffn.up_proj if len(ffn.up_projs) == 1 else ffn.module,
            develop_dtype=config.develop_dtype,
        )
        if prevs is None:
            ActivationSmoother(smooth_cache[cache_key], channels_dim=channels_dim).as_hook().register(ffn.up_projs)
        for proj in ffn.up_projs:
            proj.in_smooth_cache_key = cache_key
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_down_proj(
    ffn: DiffusionFeedForwardStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
) -> dict[str, torch.Tensor]:
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    # ffn down projection
    module_key = ffn.down_proj_key.upper()
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
        logger.debug("- %s.down_proj", ffn.name)
        cache_key = ffn.down_proj_name
        config_ipts = config.unsigned_ipts if getattr(ffn.down_proj, "unsigned", False) else config.ipts
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        channels_dim = -1 if isinstance(ffn.down_proj, nn.Linear) else 1
        smooth_cache[cache_key] = smooth_linear_modules(
            None,
            ffn.down_proj,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
            input_quantizer=Quantizer(config_ipts, channels_dim=channels_dim, key=module_key),
            inputs=block_cache[ffn.down_proj_name].inputs if block_cache else None,
            eval_inputs=block_cache[ffn.down_proj_name].inputs if block_cache else None,
            eval_module=ffn.down_proj,
            develop_dtype=config.develop_dtype,
        )
        ffn.down_proj.in_smooth_cache_key = cache_key
        ActivationSmoother(smooth_cache[cache_key], channels_dim=channels_dim).as_hook().register(ffn.down_proj)
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_parallel_qkv_up_proj(
    block: DiffusionTransformerBlockStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
    block_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    assert block.parallel
    assert len(block.ffn_struct.up_projs) >= 1
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    # region qkv proj + up proj
    attn, ffn = block.attn_structs[0], block.ffn_struct
    module_key = attn.qkv_proj_key
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
        logger.debug("- %s.qkv_proj + %s.up_proj", attn.name, ffn.name)
        cache_key = attn.q_proj_name
        modules = attn.qkv_proj + ffn.up_projs
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        smooth_cache[cache_key] = smooth_linear_modules(
            None,
            modules,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
            input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
            inputs=block_cache[attn.q_proj_name].inputs if block_cache else None,
            eval_inputs=block_cache[block.name].inputs if block_cache else None,
            eval_module=block,
            eval_kwargs=block_kwargs,
            splits=[len(attn.qkv_proj)],
            develop_dtype=config.develop_dtype,
        )
        ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(modules)
        for m in modules:
            m.in_smooth_cache_key = cache_key
    # endregion
    # region add qkv proj + add up proj
    if attn.is_self_attn():
        if block.add_ffn_struct is not None:
            smooth_cache = smooth_diffusion_up_proj(
                pre_ffn_norm=block.pre_add_ffn_norm,
                ffn=block.add_ffn_struct,
                config=config,
                smooth_cache=smooth_cache,
                block_cache=block_cache,
            )
        return smooth_cache
    module_key = attn.add_qkv_proj_key
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
        add_ffn = block.add_ffn_struct
        cache_key = attn.add_k_proj_name
        modules = attn.add_qkv_proj
        if add_ffn is None:
            logger.debug("- %s.add_qkv_proj", attn.name)
        else:
            logger.debug("- %s.add_qkv_proj + %s.up_proj", attn.name, add_ffn.name)
            modules = modules + add_ffn.up_projs
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        smooth_cache[cache_key] = smooth_linear_modules(
            None,
            modules,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(config_wgts, key=module_key, low_rank=config.wgts.low_rank),
            input_quantizer=Quantizer(config.ipts, channels_dim=-1, key=module_key),
            inputs=block_cache[attn.add_k_proj_name].inputs if block_cache else None,
            eval_inputs=block_cache[block.name].inputs if block_cache else None,
            eval_module=block,
            eval_kwargs=block_kwargs,
            develop_dtype=config.develop_dtype,
        )
        ActivationSmoother(smooth_cache[cache_key], channels_dim=-1).as_hook().register(modules)
        for m in modules:
            m.in_smooth_cache_key = cache_key
    # endregion
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_sequential_transformer_block(
    block: DiffusionTransformerBlockStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
    block_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    assert not block.parallel
    for attn in block.attn_structs:
        smooth_cache = smooth_diffusion_attention(
            attn=attn, config=config, smooth_cache=smooth_cache, block_cache=block_cache, block_kwargs=block_kwargs
        )
        smooth_cache = smooth_diffusion_qkv_proj(
            attn=attn, config=config, smooth_cache=smooth_cache, block_cache=block_cache, block_kwargs=block_kwargs
        )
        smooth_cache = smooth_diffusion_out_proj(
            attn=attn, config=config, smooth_cache=smooth_cache, block_cache=block_cache, block_kwargs=block_kwargs
        )
    if block.ffn_struct is not None:
        smooth_cache = smooth_diffusion_up_proj(
            pre_ffn_norm=block.pre_ffn_norm,
            ffn=block.ffn_struct,
            config=config,
            smooth_cache=smooth_cache,
            block_cache=block_cache,
        )
        smooth_cache = smooth_diffusion_down_proj(
            ffn=block.ffn_struct, config=config, smooth_cache=smooth_cache, block_cache=block_cache
        )
    if block.add_ffn_struct is not None:
        smooth_cache = smooth_diffusion_up_proj(
            pre_ffn_norm=block.pre_add_ffn_norm,
            ffn=block.add_ffn_struct,
            config=config,
            smooth_cache=smooth_cache,
            block_cache=block_cache,
        )
        smooth_cache = smooth_diffusion_down_proj(
            ffn=block.add_ffn_struct, config=config, smooth_cache=smooth_cache, block_cache=block_cache
        )
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_parallel_transformer_block(
    block: DiffusionTransformerBlockStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    block_cache: dict[str, IOTensorsCache] | None = None,
    block_kwargs: dict[str, tp.Any] | None = None,
) -> dict[str, torch.Tensor]:
    assert block.parallel
    assert block.ffn_struct is not None
    for attn in block.attn_structs:
        smooth_cache = smooth_diffusion_attention(
            attn=attn, config=config, smooth_cache=smooth_cache, block_cache=block_cache, block_kwargs=block_kwargs
        )
        if attn.idx == 0:
            smooth_cache = smooth_diffusion_parallel_qkv_up_proj(
                block=block,
                config=config,
                smooth_cache=smooth_cache,
                block_cache=block_cache,
                block_kwargs=block_kwargs,
            )
        else:
            smooth_cache = smooth_diffusion_qkv_proj(
                attn=attn, config=config, smooth_cache=smooth_cache, block_cache=block_cache, block_kwargs=block_kwargs
            )
        smooth_cache = smooth_diffusion_out_proj(
            attn=attn, config=config, smooth_cache=smooth_cache, block_cache=block_cache, block_kwargs=block_kwargs
        )
    smooth_cache = smooth_diffusion_down_proj(
        ffn=block.ffn_struct, config=config, smooth_cache=smooth_cache, block_cache=block_cache
    )
    if block.add_ffn_struct is not None:
        smooth_cache = smooth_diffusion_down_proj(
            ffn=block.add_ffn_struct, config=config, smooth_cache=smooth_cache, block_cache=block_cache
        )
    return smooth_cache


@torch.inference_mode()
def smooth_diffusion_module(
    module_key: str,
    module_name: str,
    module: nn.Linear | nn.Conv2d,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor],
    layer_cache: dict[str, IOTensorsCache] | None = None,
) -> dict[str, torch.Tensor]:
    assert isinstance(module, (nn.Linear, nn.Conv2d))
    logger = tools.logging.getLogger(f"{__name__}.SmoothQuant")
    needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
    needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
    if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
        logger.debug("- Smoothing Module %s", module_name)
        tools.logging.Formatter.indent_inc()
        logger.debug("- %s", module_name)
        cache_key = module_name
        channels_dim = -1 if isinstance(module, nn.Linear) else 1
        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        smooth_cache[cache_key] = smooth_linear_modules(
            None,
            module,
            scale=smooth_cache.get(cache_key, None),
            config=config.smooth.proj,
            weight_quantizer=Quantizer(config_wgts, key=module_key),
            input_quantizer=Quantizer(config.ipts, channels_dim=channels_dim, key=module_key),
            inputs=layer_cache[module_name].inputs if layer_cache else None,
            eval_inputs=layer_cache[module_name].inputs if layer_cache else None,
            eval_module=module,
            develop_dtype=config.develop_dtype,
        )
        ActivationSmoother(smooth_cache[cache_key], channels_dim=channels_dim).as_hook().register(module)
        module.in_smooth_cache_key = cache_key
        tools.logging.Formatter.indent_dec()
    else:
        logger.debug("- Skipping Module %s", module_name)
    return smooth_cache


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
    layer_cache = layer_cache or {}
    layer_kwargs = layer_kwargs or {}
    # We skip resnets since we currently cannot scale the Swish function
    visited: set[str] = set()
    for module_key, module_name, module, parent, _ in layer.named_key_modules():
        if isinstance(parent, (DiffusionAttentionStruct, DiffusionFeedForwardStruct)):
            block = parent.parent
            assert isinstance(block, DiffusionTransformerBlockStruct)
            if block.name not in visited:
                logger.debug("- Smoothing Transformer Block %s", block.name)
                visited.add(block.name)
                tools.logging.Formatter.indent_inc()
                if block.parallel:
                    smooth_cache = smooth_diffusion_parallel_transformer_block(
                        block=block,
                        config=config,
                        smooth_cache=smooth_cache,
                        block_cache=layer_cache,
                        block_kwargs=layer_kwargs,
                    )
                else:
                    smooth_cache = smooth_diffusion_sequential_transformer_block(
                        block=block,
                        config=config,
                        smooth_cache=smooth_cache,
                        block_cache=layer_cache,
                        block_kwargs=layer_kwargs,
                    )
                tools.logging.Formatter.indent_dec()
        elif isinstance(module, (nn.Linear, nn.Conv2d)):
            smooth_cache = smooth_diffusion_module(
                module_key=module_key,
                module_name=module_name,
                module=module,
                config=config,
                smooth_cache=smooth_cache,
                layer_cache=layer_cache,
            )
        else:
            needs_quant = config.enabled_wgts and config.wgts.is_enabled_for(module_key)
            needs_quant = needs_quant or (config.enabled_ipts and config.ipts.is_enabled_for(module_key))
            if needs_quant and config.smooth.enabled_proj and config.smooth.proj.is_enabled_for(module_key):
                raise NotImplementedError(f"Module {module_name} is not supported for smoothing")
            logger.debug("- Skipping Module %s", module_name)
    tools.logging.Formatter.indent_dec()


@torch.inference_mode()
def smooth_diffusion(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    smooth_cache: dict[str, torch.Tensor] | None = None,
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
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    smooth_cache = smooth_cache or {}
    if config.smooth.enabled_proj:
        if smooth_cache:
            assert smooth_cache.get("proj.fuse_when_possible", True) == config.smooth.proj.fuse_when_possible
    if config.smooth.enabled_attn:
        if smooth_cache:
            assert smooth_cache.get("attn.fuse_when_possible", True) == config.smooth.attn.fuse_when_possible
    if not smooth_cache:
        with tools.logging.redirect_tqdm():
            for _, (layer, layer_cache, layer_kwargs) in tqdm(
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
                smooth_diffusion_layer(
                    layer=layer,
                    config=config,
                    smooth_cache=smooth_cache,
                    layer_cache=layer_cache,
                    layer_kwargs=layer_kwargs,
                )
    else:
        for layer in model.block_structs:
            smooth_diffusion_layer(layer=layer, config=config, smooth_cache=smooth_cache)
    if config.smooth.enabled_proj:
        smooth_cache.setdefault("proj.fuse_when_possible", config.smooth.proj.fuse_when_possible)
    if config.smooth.enabled_attn:
        smooth_cache.setdefault("attn.fuse_when_possible", config.smooth.attn.fuse_when_possible)
    return smooth_cache
