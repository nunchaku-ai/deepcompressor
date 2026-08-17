# -*- coding: utf-8 -*-
"""Building and placing the denoising model, up to the quantization.

Everything that turns a run configuration into a model the calibration passes can walk:
choosing build and target devices, streaming placement around the transformer blocks,
attaching the on-disk weight store, and the graph transforms with their pruning. The order
of these steps is load-bearing; `prepare_denoiser` is the one function that knows it.
"""

import gc
import os
import typing as tp
from dataclasses import dataclass

import torch

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.dist import DistributedPtqContext
from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.graph.spec import GraphTransformSpec
from deepcompressor.graph.transform import prune_graph_transform_sources
from deepcompressor.graph.workflow import prepare_graph_transforms
from deepcompressor.nn.residency import ModuleResidency, move_module
from deepcompressor.utils.common import tree_map

__all__ = [
    "PreparedDenoiser",
    "apply_configured_graph_transforms",
    "declared_transformer_blocks",
    "prepare_denoiser",
    "prune_configured_graph_transform_sources",
    "release_unused_pipeline_components",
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
