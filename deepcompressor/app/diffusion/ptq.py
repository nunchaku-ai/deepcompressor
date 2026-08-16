import gc
import json
import os
import pprint
import sys
import traceback
import typing as tp
from dataclasses import dataclass

import torch
from diffusers import DiffusionPipeline

from deepcompressor.app.llm.nn.patch import patch_attention, patch_gemma_rms_norm
from deepcompressor.app.llm.ptq import ptq as llm_ptq
from deepcompressor.utils import tools
from deepcompressor.app.diffusion.config import (
    DiffusionPtqCacheConfig,
    DiffusionPtqRunConfig,
    DiffusionQuantCacheConfig,
    DiffusionQuantConfig,
)
from deepcompressor.app.diffusion.dist import DistributedPtqContext, atomic_torch_save
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.app.diffusion.quant import (
    load_diffusion_weights_state_dict,
    quantize_diffusion_activations,
    quantize_diffusion_weights,
    rotate_diffusion,
    smooth_diffusion,
)
from deepcompressor.app.diffusion.quant.memory import collect_activation_orig_weights
from deepcompressor.app.diffusion.quant.stage_checkpoint import StageCheckpoint
from deepcompressor.app.diffusion.quant.utils import report_unkeyed_modules
from deepcompressor.app.diffusion.selectors import expand_selector_args
from deepcompressor.graph.spec import GraphTransformSpec
from deepcompressor.graph.transform import prune_graph_transform_sources
from deepcompressor.graph.workflow import prepare_graph_transforms
from deepcompressor.nn.residency import ModuleResidency, iter_hook_owned_modules, move_module
from deepcompressor.utils.common import tree_map

__all__ = [
    "apply_configured_graph_transforms",
    "declared_transformer_blocks",
    "prune_configured_graph_transform_sources",
    "ptq",
]


def declared_transformer_blocks(model: torch.nn.Module, plugin) -> list[torch.nn.Module]:
    """The blocks the model is a stack of, before the calibration struct is built.

    Offloading has to know which modules are the stack while the model is still on the host,
    which is earlier than the calibration struct exists. The block objects survive the graph
    transforms -- fusing a projection replaces a module inside a block, never the block -- so
    asking early is safe.

    A plugin that declares a layout answers directly. One that builds its own struct instead
    declares nothing, so the struct is built to ask it; that reads structure only and runs no
    forward, and it is the path Klein and the other custom-struct models take.

    Args:
        model (`nn.Module`):
            The denoising model.
        plugin (`DiffusionModelPlugin` or `None`):
            The plugin claiming the model, if one does.

    Returns:
        `list[nn.Module]`:
            The blocks, or empty when nothing can describe the model.
    """
    layout = plugin.dit_model_layout(model) if plugin is not None else None
    if layout is not None:
        return [*(layout.transformer_blocks or []), *(layout.single_transformer_blocks or [])]
    try:
        struct = DiffusionModelStruct.construct(model)
    except Exception:  # noqa: BLE001 - the conventional stacks below are the last resort
        # A custom-struct model whose struct only builds after its graph transform (Klein)
        # cannot answer through the struct this early. The diffusers convention is enough
        # here: streaming needs the block objects, and those survive the transforms.
        blocks: list[torch.nn.Module] = []
        for stack_name in ("transformer_blocks", "single_transformer_blocks"):
            stack = getattr(model, stack_name, None)
            if isinstance(stack, torch.nn.ModuleList):
                blocks.extend(stack)
        return blocks
    return [block.module for block in struct.block_structs]


def release_unused_pipeline_components(pipeline: tp.Any, config: DiffusionPtqRunConfig) -> list[str]:
    """Drop the pipeline components nothing downstream will touch.

    The quantization passes read cached activations, so with generation and evaluation both
    skipped the text encoder and the VAE are never called again -- but they stay resident, and
    under offloading "resident" means host memory, once per rank. On a model whose encoder is
    the size of its denoiser that decides whether four ranks fit at all.

    Only fires when nothing else claims them: LoRA loading and text-encoder quantization both
    reach into the pipeline, and a run that generates obviously needs all of it.

    Returns:
        `list[str]`:
            The names of the components that were released.
    """
    if not (config.skip_gen and config.skip_eval):
        return []
    if config.pipeline.lora is not None or (config.text is not None and config.text.is_enabled()):
        return []
    if isinstance(pipeline, torch.nn.Module) or not hasattr(pipeline, "components"):
        return []
    denoiser = getattr(pipeline, "unet", None) or getattr(pipeline, "transformer", None)
    released = []
    for name, component in list(pipeline.components.items()):
        if not isinstance(component, torch.nn.Module) or component is denoiser:
            continue
        setattr(pipeline, name, None)
        released.append(name)
    if released:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return released


def _link_cache_file(source: str, destination: str, destination_dir: str) -> None:
    """Create a relative cache symlink, accepting an existing link to the same file."""
    target = os.path.relpath(source, destination_dir)
    try:
        os.symlink(target, destination)
    except FileExistsError:
        try:
            same_file = os.path.samefile(source, destination)
        except OSError:
            same_file = False
        if not same_file:
            raise


def _graph_transform_inputs(model: torch.nn.Module, sample: dict) -> tuple[tuple, dict]:
    device = next(model.parameters()).device

    def move_to_model_device(value):
        return value.to(device=device) if isinstance(value, torch.Tensor) else value

    return (
        tree_map(move_to_model_device, sample.get("input_args", ())),
        tree_map(move_to_model_device, sample.get("input_kwargs", {})),
    )


def apply_configured_graph_transforms(
    model: torch.nn.Module,
    config: DiffusionPtqRunConfig,
    *,
    automatic: bool = False,
    automatic_spec_path: str = "",
    sample: dict | None = None,
) -> GraphTransformSpec | None:
    if not (automatic or config.graph_spec or config.refresh_graph_spec):
        return None
    if sample is None:
        sample = config.quant.calib.load_sample(map_location="cpu")
    input_args, input_kwargs = _graph_transform_inputs(model, sample)
    spec_path = (
        config.graph_spec
        or automatic_spec_path
        or os.path.join("configs", "graph", f"{config.pipeline.name}.graph.yaml")
    )
    return prepare_graph_transforms(
        model,
        *input_args,
        spec_path=spec_path,
        refresh=config.refresh_graph_spec,
        probe_config={"pipeline": config.pipeline.name},
        **input_kwargs,
    )


def _build_device(
    plugin,
    config: DiffusionPtqRunConfig,
    target_device: torch.device,
    *,
    offload_layers: bool,
) -> torch.device:
    """Where the pipeline is built, before anything is moved.

    Offloading builds on the host: the blocks never all sit on the device at once, so putting
    them there first would defeat the point and would not fit the model that needed it.
    """
    if offload_layers:
        return torch.device("cpu")
    preferred = plugin.build_device(config.pipeline) if plugin is not None else target_device
    return torch.device(preferred) if torch.device(preferred).type == "cpu" else target_device


def _place_denoiser(
    raw_model: torch.nn.Module,
    plugin,
    *,
    model_name: str,
    target_device: torch.device,
    offload_layers: bool,
) -> tuple[ModuleResidency, list[torch.nn.Module]]:
    """Put the denoising model where the calibration will look for it.

    Without offloading this is the move to the device it has always been. With it, everything
    that is not a block -- the embeddings, the output head -- is moved once, because every
    pass needs it and it is small; the blocks stay on the host and travel one at a time.

    Args:
        raw_model (`nn.Module`):
            The denoising model.
        plugin (`DiffusionModelPlugin` or `None`):
            The plugin claiming the model.
        model_name (`str`):
            The pipeline name, for the error when nothing describes the blocks.
        target_device (`torch.device`):
            Where the work happens.
        offload_layers (`bool`):
            Whether the blocks are streamed rather than resident.

    Returns:
        `tuple[ModuleResidency, list[nn.Module]]`:
            The residency the passes travel under, and the blocks it streams.
    """
    residency = ModuleResidency(target_device, enabled=offload_layers)
    if not offload_layers:
        raw_model.to(target_device)
        return residency, []
    blocks = declared_transformer_blocks(raw_model, plugin)
    if not blocks:
        raise RuntimeError(
            f"quant.calib.offload_layers is set but no plugin describes the blocks of {model_name}; "
            "without them there is nothing to stream and the model would run on the host"
        )
    move_module(raw_model, "cpu")
    block_ids = {id(block) for block in blocks}
    _place_around_blocks(raw_model, block_ids, target_device)
    return residency, blocks


def _place_around_blocks(module: torch.nn.Module, block_ids: set[int], device: torch.device) -> None:
    """Move everything that is not a streamed block, leaving the blocks on the host.

    A subtree with no block in it is moved whole. A subtree that holds blocks is descended into
    rather than skipped: it may be a bare stack, in which case there is nothing else to find, or
    it may be a stack with layers of its own -- H3's token refiner ends in a norm that no forward
    can reach on the host once the blocks around it are running on the device.
    """
    for child in module.children():
        if id(child) in block_ids:
            continue
        if any(id(inner) in block_ids for inner in child.modules()):
            _place_around_blocks(child, block_ids, device)
        else:
            move_module(child, device)
    # Parameters and buffers held directly by a container, which no child move would reach.
    for name, parameter in module.named_parameters(recurse=False):
        parameter.data = parameter.data.to(device=device)
    for name, buffer in module.named_buffers(recurse=False):
        if buffer is not None:
            setattr(module, name, buffer.to(device=device))


def prune_configured_graph_transform_sources(
    model: torch.nn.Module,
    spec: GraphTransformSpec,
    config: DiffusionPtqRunConfig,
    *,
    sample: dict | None = None,
) -> tuple[str, ...]:
    if sample is None:
        sample = config.quant.calib.load_sample(map_location="cpu")
    input_args, input_kwargs = _graph_transform_inputs(model, sample)
    return prune_graph_transform_sources(
        model,
        spec,
        verification_args=tuple(input_args),
        verification_kwargs=input_kwargs,
    )


def build_stage_checkpoints(
    resume_dirpath: str,
    config: DiffusionQuantConfig,
    dist: DistributedPtqContext,
) -> dict[str, StageCheckpoint]:
    """One checkpoint per calibration pass, all under one directory.

    The fingerprint is the cache key the configuration already computes for its stages, which is
    exactly the question a resumed run needs answered: were the finished blocks produced by this
    quantization, or a different one. Reusing it means the two cannot drift apart.

    Args:
        resume_dirpath (`str`):
            Where to keep them. Empty disables the whole mechanism.
        config (`DiffusionQuantConfig`):
            The quantization configuration, read for its fingerprint.
        dist (`DistributedPtqContext`):
            Which rank this is; only the main one writes.

    Returns:
        `dict[str, StageCheckpoint]`:
            Keyed by pass name -- ``smooth``, ``lowrank``, ``wgts-range``, ``gptq``.
    """
    if not resume_dirpath:
        return {}
    fingerprint = "|".join(config.generate_dirnames()) if hasattr(config, "generate_dirnames") else repr(config)
    return {
        stage: StageCheckpoint(
            os.path.join(resume_dirpath, stage),
            fingerprint,
            enabled=True,
            is_main_process=dist.is_main_process,
        )
        for stage in ("smooth", "lowrank", "wgts-range", "gptq")
    }


def ptq(  # noqa: C901
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    cache: DiffusionPtqCacheConfig | None = None,
    load_dirpath: str = "",
    save_dirpath: str = "",
    copy_on_save: bool = False,
    save_model: bool = False,
    cache_read_only: bool = False,
    dist: DistributedPtqContext | None = None,
    probe_weights: dict[str, torch.Tensor] | None = None,
    resume_dirpath: str = "",
) -> DiffusionModelStruct:
    """Post-training quantization of a diffusion model.

    Args:
        model (`DiffusionModelStruct`):
            The diffusion model.
        config (`DiffusionQuantConfig`):
            The diffusion model post-training quantization configuration.
        cache (`DiffusionPtqCacheConfig`, *optional*, defaults to `None`):
            The diffusion model quantization cache path configuration.
        load_dirpath (`str`, *optional*, defaults to `""`):
            The directory path to load the quantization checkpoint.
        save_dirpath (`str`, *optional*, defaults to `""`):
            The directory path to save the quantization checkpoint.
        copy_on_save (`bool`, *optional*, defaults to `False`):
            Whether to copy the cache to the save directory.
        save_model (`bool`, *optional*, defaults to `False`):
            Whether to save the quantized model checkpoint.
        cache_read_only (`bool`, *optional*, defaults to `False`):
            Whether to use the shared cache only for loading.
        dist (`DistributedPtqContext` or `None`, *optional*, defaults to `None`):
            Shared distributed orchestration context.
        resume_dirpath (`str`, *optional*, defaults to `""`):
            Where each calibration pass leaves the blocks it finishes, so that a run interrupted
            part way through resumes instead of starting again. Empty keeps the old behaviour, in
            which a pass produces nothing until its last block.
        probe_weights (`dict[str, torch.Tensor]` or `None`, *optional*, defaults to `None`):
            A dictionary to fill with the weights as they stood just before quantization, for a
            probe to compare the quantized model against afterwards. Filled after smoothing,
            because smoothing is exact -- it moves scale between a module and the one before it
            and the model computes the same function -- so the weight quantizer's own error is
            the distance from the smoothed weight, not from the one the checkpoint shipped.

    Returns:
        `DiffusionModelStruct`:
            The quantized diffusion model.
    """
    logger = tools.logging.getLogger(__name__)
    dist = dist or DistributedPtqContext.create()
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    load_device = next(model.module.parameters()).device

    report_unkeyed_modules(model, logger)

    quant_wgts = config.enabled_wgts
    quant_ipts = config.enabled_ipts
    quant_opts = config.enabled_opts
    quant_acts = quant_ipts or quant_opts
    quant = quant_wgts or quant_acts

    stage_checkpoints = build_stage_checkpoints(resume_dirpath, config, dist)
    if stage_checkpoints:
        logger.info("* Resumable: keeping finished blocks under %s", resume_dirpath)
    load_model_path, load_path, save_path = "", None, None
    if load_dirpath:
        load_path = DiffusionQuantCacheConfig(
            smooth=os.path.join(load_dirpath, "smooth.pt"),
            branch=os.path.join(load_dirpath, "branch.pt"),
            wgts=os.path.join(load_dirpath, "wgts.pt"),
            acts=os.path.join(load_dirpath, "acts.pt"),
        )
        load_model_path = os.path.join(load_dirpath, "model.pt")
        if dist.path_exists(load_model_path):
            if config.enabled_wgts and config.wgts.enabled_low_rank:
                if dist.path_exists(load_path.branch):
                    load_model = True
                else:
                    logger.warning(f"Model low-rank branch checkpoint {load_path.branch} does not exist")
                    load_model = False
            else:
                load_model = True
            if load_model:
                logger.info(f"* Loading model from {load_model_path}")
                save_dirpath = ""  # do not save the model if loading
        else:
            logger.warning(f"Model checkpoint {load_model_path} does not exist")
            load_model = False
    else:
        load_model = False
    if save_dirpath:
        os.makedirs(save_dirpath, exist_ok=True)
        save_path = DiffusionQuantCacheConfig(
            smooth=os.path.join(save_dirpath, "smooth.pt"),
            branch=os.path.join(save_dirpath, "branch.pt"),
            wgts=os.path.join(save_dirpath, "wgts.pt"),
            acts=os.path.join(save_dirpath, "acts.pt"),
        )
    else:
        save_model = False

    if quant and config.enabled_rotation:
        logger.info("* Rotating model for quantization")
        tools.logging.Formatter.indent_inc()
        rotate_diffusion(model, config=config)
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()

    # region smooth quantization
    if quant and config.enabled_smooth:
        logger.info("* Smoothing model for quantization")
        tools.logging.Formatter.indent_inc()
        load_from = ""
        if load_path and dist.path_exists(load_path.smooth):
            load_from = load_path.smooth
        elif cache and cache.path.smooth and dist.path_exists(cache.path.smooth):
            load_from = cache.path.smooth
        if load_from:
            logger.info(f"- Loading smooth scales from {load_from}")
            smooth_cache = torch.load(load_from, map_location=load_device)
            smooth_diffusion(model, config, smooth_cache=smooth_cache)
        else:
            logger.info("- Generating smooth scales")
            smooth_num_samples = getattr(config.calib, "smooth_num_samples", -1)
            orig_num_samples = config.calib.num_samples
            if smooth_num_samples > 0 and (orig_num_samples < 0 or smooth_num_samples < orig_num_samples):
                logger.info(f"- Using {smooth_num_samples} samples for smooth calibration")
                config.calib.num_samples = smooth_num_samples
            try:
                smooth_cache = smooth_diffusion(model, config, checkpoint=stage_checkpoints.get("smooth"))
            finally:
                config.calib.num_samples = orig_num_samples
            if cache and not cache_read_only and cache.path.smooth:
                logger.info(f"- Saving smooth scales to {cache.path.smooth}")
                os.makedirs(cache.dirpath.smooth, exist_ok=True)
                atomic_torch_save(smooth_cache, cache.path.smooth)
                load_from = cache.path.smooth
        if save_path:
            if not copy_on_save and load_from:
                logger.info(f"- Linking smooth scales to {save_path.smooth}")
                _link_cache_file(load_from, save_path.smooth, save_dirpath)
            else:
                logger.info(f"- Saving smooth scales to {save_path.smooth}")
                atomic_torch_save(smooth_cache, save_path.smooth)
        del smooth_cache
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()
    # endregion
    # region collect original state dict
    if config.needs_acts_quantizer_cache:
        if load_path and dist.path_exists(load_path.acts):
            orig_state_dict = None
        elif cache and cache.path.acts and dist.path_exists(cache.path.acts):
            orig_state_dict = None
        else:
            orig_state_dict = collect_activation_orig_weights(model, dist=dist)
    else:
        orig_state_dict = None
    if probe_weights is not None:
        # Activation calibration releases its snapshot a layer at a time as it finishes with it,
        # and the probe runs at the end and needs all of it. A second dictionary over the same
        # tensors costs nothing and is not affected by that release.
        probe_weights.update(orig_state_dict if orig_state_dict else collect_activation_orig_weights(model, dist=dist))
    # endregion
    if load_model:
        logger.info(f"* Loading model checkpoint from {load_model_path}")
        load_diffusion_weights_state_dict(
            model,
            config,
            state_dict=torch.load(load_model_path, map_location=load_device),
            branch_state_dict=(
                torch.load(load_path.branch, map_location=load_device) if dist.path_exists(load_path.branch) else None
            ),
        )
        gc.collect()
        torch.cuda.empty_cache()
    elif quant_wgts:
        logger.info("* Quantizing weights")
        tools.logging.Formatter.indent_inc()
        quantizer_state_dict, quantizer_load_from = None, ""
        if load_path and dist.path_exists(load_path.wgts):
            quantizer_load_from = load_path.wgts
        elif cache and cache.path.wgts and dist.path_exists(cache.path.wgts):
            quantizer_load_from = cache.path.wgts
        if quantizer_load_from:
            logger.info(f"- Loading weight settings from {quantizer_load_from}")
            quantizer_state_dict = torch.load(quantizer_load_from, map_location=load_device)
        branch_state_dict, branch_load_from = None, ""
        if load_path and dist.path_exists(load_path.branch):
            branch_load_from = load_path.branch
        elif cache and cache.path.branch and dist.path_exists(cache.path.branch):
            branch_load_from = cache.path.branch
        if branch_load_from:
            logger.info(f"- Loading branch settings from {branch_load_from}")
            branch_state_dict = torch.load(branch_load_from, map_location=load_device)
        if not quantizer_load_from:
            logger.info("- Generating weight settings")
        if not branch_load_from:
            logger.info("- Generating branch settings")
        branch_only = os.environ.get("DEEPCOMPRESSOR_PTQ_STAGE", "").lower() == "branch"
        quantizer_state_dict, branch_state_dict, scale_state_dict = quantize_diffusion_weights(
            model,
            config,
            quantizer_state_dict=quantizer_state_dict,
            branch_state_dict=branch_state_dict,
            return_with_scale_state_dict=bool(save_dirpath),
            branch_only=branch_only,
            dist=dist.runtime,
            checkpoints=stage_checkpoints,
        )
        if not branch_only and not quantizer_load_from and cache and not cache_read_only and cache.dirpath.wgts:
            logger.info(f"- Saving weight settings to {cache.path.wgts}")
            os.makedirs(cache.dirpath.wgts, exist_ok=True)
            atomic_torch_save(quantizer_state_dict, cache.path.wgts)
            quantizer_load_from = cache.path.wgts
        if not branch_load_from and cache and not cache_read_only and cache.dirpath.branch:
            logger.info(f"- Saving branch settings to {cache.path.branch}")
            os.makedirs(cache.dirpath.branch, exist_ok=True)
            atomic_torch_save(branch_state_dict, cache.path.branch)
            branch_load_from = cache.path.branch
        if save_path:
            if not copy_on_save and quantizer_load_from:
                logger.info(f"- Linking weight settings to {save_path.wgts}")
                _link_cache_file(quantizer_load_from, save_path.wgts, save_dirpath)
            else:
                logger.info(f"- Saving weight settings to {save_path.wgts}")
                atomic_torch_save(quantizer_state_dict, save_path.wgts)
            if not copy_on_save and branch_load_from:
                logger.info(f"- Linking branch settings to {save_path.branch}")
                _link_cache_file(branch_load_from, save_path.branch, save_dirpath)
            else:
                logger.info(f"- Saving branch settings to {save_path.branch}")
                atomic_torch_save(branch_state_dict, save_path.branch)
        if save_model:
            logger.info(f"- Saving model to {save_dirpath}")
            atomic_torch_save(scale_state_dict, os.path.join(save_dirpath, "scale.pt"))
            atomic_torch_save(model.module.state_dict(), os.path.join(save_dirpath, "model.pt"))
        del quantizer_state_dict, branch_state_dict, scale_state_dict
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()
    if quant_acts:
        logger.info("  * Quantizing activations")
        tools.logging.Formatter.indent_inc()
        if config.needs_acts_quantizer_cache:
            load_from = ""
            if load_path and dist.path_exists(load_path.acts):
                load_from = load_path.acts
            elif cache and cache.path.acts and dist.path_exists(cache.path.acts):
                load_from = cache.path.acts
            if load_from:
                logger.info(f"- Loading activation settings from {load_from}")
                quantizer_state_dict = torch.load(load_from, map_location=load_device)
                quantize_diffusion_activations(
                    model, config, quantizer_state_dict=quantizer_state_dict, orig_state_dict=orig_state_dict
                )
            else:
                logger.info("- Generating activation settings")
                quantizer_state_dict = quantize_diffusion_activations(model, config, orig_state_dict=orig_state_dict)
                if cache and not cache_read_only and cache.dirpath.acts and quantizer_state_dict is not None:
                    logger.info(f"- Saving activation settings to {cache.path.acts}")
                    os.makedirs(cache.dirpath.acts, exist_ok=True)
                    atomic_torch_save(quantizer_state_dict, cache.path.acts)
                load_from = cache.path.acts
            if save_dirpath:
                if not copy_on_save and load_from:
                    logger.info(f"- Linking activation quantizer settings to {save_path.acts}")
                    _link_cache_file(load_from, save_path.acts, save_dirpath)
                else:
                    logger.info(f"- Saving activation quantizer settings to {save_path.acts}")
                    atomic_torch_save(quantizer_state_dict, save_path.acts)
            del quantizer_state_dict
        else:
            logger.info("- No need to generate/load activation quantizer settings")
            quantize_diffusion_activations(model, config, orig_state_dict=orig_state_dict)
        tools.logging.Formatter.indent_dec()
        del orig_state_dict
        gc.collect()
        torch.cuda.empty_cache()
    return model


@dataclass
class PreparedDenoiser:
    """A denoising model built, placed, and graph-transformed, ready to be quantized or probed."""

    pipeline: tp.Any
    raw_model: torch.nn.Module
    model: DiffusionModelStruct
    residency: ModuleResidency
    streamed_blocks: list[torch.nn.Module]
    target_device: torch.device
    deferred_pipeline_move: bool


def prepare_denoiser(config: DiffusionPtqRunConfig, *, dist: DistributedPtqContext) -> PreparedDenoiser:
    """Build the denoising model exactly as a quantization run does, up to the quantization.

    Several things here are load-bearing and none of them are obvious. Whether the patches are
    applied at build time depends on whether a graph transform will run, because the transform
    expects the unpatched graph. The transform is applied inside the streaming context, because
    it is a whole-model pass and the blocks may live on the host. And the sources a transform
    subsumed are pruned afterwards, which removes modules.

    Each of those changes which modules exist and what they are called, and the quantization
    caches are keyed on the configuration rather than on the model, so a caller that prepared the
    model even slightly differently would load a cache written for a different set of modules and
    fail somewhere far away. That is why this is one function and not a recipe to follow.

    Args:
        config (`DiffusionPtqRunConfig`):
            The run configuration.
        dist (`DistributedPtqContext`):
            The distributed context, which decides the device.

    Returns:
        `PreparedDenoiser`:
            The model and everything the caller needs to keep alongside it.
    """
    plugin = model_plugin_registry.maybe_get(config.pipeline.name)
    automatic_graph_spec = plugin.automatic_graph_spec_path(config.pipeline) if plugin is not None else ""
    use_graph_transform = bool(config.graph_spec or config.refresh_graph_spec or automatic_graph_spec)
    target_device = dist.device if dist.is_distributed else torch.device(config.pipeline.device)
    offload_layers = bool(config.quant.calib.offload_layers)
    build_device = _build_device(plugin, config, target_device, offload_layers=offload_layers)
    deferred_pipeline_move = torch.device(build_device).type == "cpu" and target_device.type != "cpu"
    pipeline = config.pipeline.build(device=build_device, apply_patches=not use_graph_transform)
    if plugin is not None:
        raw_model = plugin.extract_model(pipeline)
    else:
        raw_model = pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer
    residency, streamed_blocks = _place_denoiser(
        raw_model,
        plugin,
        model_name=config.pipeline.name,
        target_device=target_device,
        offload_layers=offload_layers,
    )
    # After placement: the streamed blocks are on the host, which is where the store swaps
    # parameters for file-backed views; whatever placement moved to the device is skipped.
    from .quant.store_setup import attach_weight_store

    attach_weight_store(raw_model, config.quant, dist)
    # The transform runs the model, so the blocks are streamed for it too; without this the
    # one pass that has to see the whole model would put the whole model on the device.
    with residency.streaming(streamed_blocks):
        graph_spec = apply_configured_graph_transforms(
            raw_model,
            config,
            automatic=bool(automatic_graph_spec),
            automatic_spec_path=automatic_graph_spec,
        )
    # A pipeline is handed to the struct when something knows how to describe that pipeline;
    # otherwise the denoiser the plugin already extracted is what gets described. Modular
    # pipelines are the case that needs this -- they are not nn.Modules and no factory claims
    # them, while their denoiser is claimed by the plugin's own declared model types.
    model_plugin_registry.bind_struct_factories()
    describable = type(pipeline) in DiffusionModelStruct._factories
    model = DiffusionModelStruct.construct(
        pipeline if describable and not isinstance(pipeline, torch.nn.Module) else raw_model
    )
    if graph_spec is not None:
        with residency.streaming(streamed_blocks):
            prune_configured_graph_transform_sources(raw_model, graph_spec, config)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return PreparedDenoiser(
        pipeline=pipeline,
        raw_model=raw_model,
        model=model,
        residency=residency,
        streamed_blocks=streamed_blocks,
        target_device=target_device,
        deferred_pipeline_move=deferred_pipeline_move,
    )


def main(config: DiffusionPtqRunConfig, logging_level: int = tools.logging.DEBUG) -> DiffusionPipeline:
    """Post-training quantization of a diffusion model.

    Args:
        config (`DiffusionPtqRunConfig`):
            The diffusion model post-training quantization configuration.
        logging_level (`int`, *optional*, defaults to `logging.DEBUG`):
            The logging level.

    Returns:
        `DiffusionPipeline`:
            The diffusion pipeline with quantized model.
    """
    dist = DistributedPtqContext.create()
    config_path, log_path = dist.prepare_output(config.output)
    config.dump(path=config_path)
    tools.logging.setup(path=log_path, level=logging_level)
    logger = tools.logging.getLogger(__name__)

    logger.info("=== Configurations ===")
    tools.logging.info(config.formatted_str(), logger=logger)
    logger.info("=== Dumped Configurations ===")
    tools.logging.info(pprint.pformat(config.dump(), indent=2, width=120), logger=logger)
    logger.info("=== Output Directory ===")
    logger.info(config.output.job_dirpath)

    logger.info("=== Start Evaluating ===")
    logger.info("* Building diffusion model pipeline")
    tools.logging.Formatter.indent_inc()
    prepared = prepare_denoiser(config, dist=dist)
    pipeline = prepared.pipeline
    target_device, deferred_pipeline_move = prepared.target_device, prepared.deferred_pipeline_move
    released = release_unused_pipeline_components(pipeline, config)
    if released:
        logger.info(f"* Released {', '.join(released)}: this run neither generates nor evaluates")
    if "nf4" not in config.pipeline.name and "gguf" not in config.pipeline.name:
        model = prepared.model
        print(model.config)
        tools.logging.Formatter.indent_dec()
        save_dirpath = os.path.join(config.output.running_job_dirpath, "cache")
        if config.save_model:
            if config.save_model.lower() in ("false", "none", "null", "nil"):
                save_model = False
            elif config.save_model.lower() in ("true", "default"):
                save_dirpath, save_model = os.path.join(config.output.running_job_dirpath, "model"), True
            else:
                save_dirpath, save_model = config.save_model, True
        else:
            save_model = False
        model = ptq(
            model,
            config.quant,
            cache=config.cache,
            load_dirpath=config.load_from,
            save_dirpath=save_dirpath if dist.save_outputs else "",
            copy_on_save=config.copy_on_save,
            save_model=save_model and dist.save_outputs,
            cache_read_only=dist.cache_read_only,
            resume_dirpath=config.resume,
            dist=dist,
        )
    if config.pipeline.lora is not None:
        if isinstance(pipeline, torch.nn.Module):
            raise TypeError("LoRA loading requires a diffusion pipeline, not a bare denoising module")
        load_from = ""
        if config.quant.enabled_smooth:
            if config.load_from and dist.path_exists(os.path.join(config.load_from, "smooth.pt")):
                load_from = os.path.join(config.load_from, "smooth.pt")
            elif config.cache and config.cache.path and dist.path_exists(config.cache.path.smooth):
                load_from = config.cache.path.smooth
            elif dist.path_exists(os.path.join(save_dirpath, "smooth.pt")):
                load_from = os.path.join(save_dirpath, "smooth.pt")
            logger.info(f"* Loading smooth scales from {load_from}")
        config.pipeline.load_lora(pipeline, smooth_cache=torch.load(load_from) if load_from else None)
    if dist.save_outputs and config.text is not None and config.text.is_enabled():
        if isinstance(pipeline, torch.nn.Module):
            raise TypeError("Text encoder PTQ requires a diffusion pipeline")
        for encoder_name, encoder, tokenizer in config.pipeline.extract_text_encoders(pipeline):
            logger.info(f"* Post-training quantizing the text encoder {encoder_name}")
            if deferred_pipeline_move:
                encoder = encoder.to(target_device)
                setattr(pipeline, encoder_name, encoder)
            patch_attention(encoder)
            patch_gemma_rms_norm(encoder)
            save_dirpath = os.path.join(save_dirpath, "encoder")
            setattr(
                pipeline,
                encoder_name,
                llm_ptq(
                    encoder,
                    tokenizer,
                    config.text,
                    cache=config.text_cache,
                    load_dirpath=os.path.join(config.load_from, "encoder") if config.load_from else "",
                    save_dirpath=save_dirpath,
                    copy_on_save=config.copy_on_save,
                    save_model=save_model,
                ),
            )
    config.eval.gen_root = config.eval.gen_root.format(
        output=config.output.running_dirpath, job=config.output.running_job_dirname
    )
    if config.skip_eval and dist.save_outputs:
        logger.info("* Skipping generation and evaluation")
    elif dist.save_outputs:
        if isinstance(pipeline, torch.nn.Module):
            raise TypeError("Evaluation of a bare denoising module requires a plugin override")
        if deferred_pipeline_move and not config.skip_gen:
            offload_eval = bool(getattr(getattr(config.quant, "calib", None), "offload_layers", False))
            if offload_eval and hasattr(pipeline, "enable_sequential_cpu_offload"):
                # The pipeline was built on the host because the denoiser does not fit the
                # device; moving it wholesale for generation would undo exactly that. Stream
                # modules through the device instead, so generation runs on the same memory
                # budget the calibration did.
                logger.info(f"* Enabling sequential CPU offload for generation on {target_device}")
                pipeline.enable_sequential_cpu_offload(device=target_device)
                # Accelerate only manages registered submodules. The low-rank branches live in
                # forward hooks, so they would stay on the host while their inputs arrive on the
                # device; they are rank-64 factors, so pinning them to the device costs nothing.
                pinned = 0
                for component in pipeline.components.values():
                    if isinstance(component, torch.nn.Module):
                        for owned in iter_hook_owned_modules(component):
                            owned.to(device=target_device)
                            pinned += 1
                if pinned:
                    logger.info(f"* Pinned {pinned} hook-owned modules to {target_device}")
            else:
                pipeline = pipeline.to(target_device)
        logger.info(f"* Evaluating model {'(skipping generation)' if config.skip_gen else ''}")
        tools.logging.Formatter.indent_inc()
        results = config.eval.evaluate(pipeline, skip_gen=config.skip_gen, task=config.pipeline.task)
        tools.logging.Formatter.indent_dec()
        if results is not None:
            logger.info(f"* Saving results to {config.output.job_dirpath}")
            with open(config.output.get_running_job_path("results.json"), "w") as f:
                json.dump(results, f, indent=2, sort_keys=True)
    dist.finish_output(config.output)
    return pipeline


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    config, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(expand_selector_args(sys.argv[1:]))
    assert isinstance(config, DiffusionPtqRunConfig)
    if len(unused_cfgs) > 0:
        tools.logging.warning(f"Unused configurations: {unused_cfgs}")
    if unused_args is not None:
        tools.logging.warning(f"Unused arguments: {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"
    try:
        main(config, logging_level=tools.logging.DEBUG)
    except Exception as e:
        tools.logging.Formatter.indent_reset()
        tools.logging.error("=== Error ===")
        tools.logging.error(traceback.format_exc())
        tools.logging.shutdown()
        traceback.print_exc()
        # All torchrun workers share the same output lock.  Only rank 0 owns it;
        # allowing every rank to rename the directory races and can mask the
        # original failure with FileNotFoundError.
        if int(os.environ.get("RANK", "0")) == 0:
            config.output.unlock(error=True)
        raise e
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
