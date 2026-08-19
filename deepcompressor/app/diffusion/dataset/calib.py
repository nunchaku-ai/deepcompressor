# -*- coding: utf-8 -*-
"""Calibration dataset for diffusion models."""

import os
import random
import typing as tp
from collections import OrderedDict
from dataclasses import _MISSING_TYPE, MISSING, dataclass

import torch
import torch.nn as nn
import torch.utils.data
from omniconfig import configclass

from deepcompressor.data.cache import (
    IOTensorsCache,
    ModuleForwardInput,
    TensorCache,
    TensorsCache,
)
from deepcompressor.data.utils.reshape import AttentionInputReshapeFn, LinearReshapeFn
from deepcompressor.dataset.action import CacheAction, ConcatCacheAction
from deepcompressor.dataset.cache import BaseCalibCacheLoader
from deepcompressor.dataset.config import BaseDataLoaderConfig
from deepcompressor.utils.common import tree_collate

from deepcompressor.app.diffusion.nn.grouping import iter_projection_groups, unite_shared_inputs
from deepcompressor.app.diffusion.nn.struct import DiffusionBlockStruct, DiffusionModelStruct
from deepcompressor.app.diffusion.dataset.base import DiffusionDataset
from deepcompressor.app.diffusion.models import model_plugin_registry
from deepcompressor.app.diffusion.models.base import (
    ActivationCacheLayout,
    CachedActivation,
    CachedArgument,
)
from deepcompressor.app.diffusion.models.layouts import DEFAULT_BLOCK_REPLAY_LAYOUT

__all__ = [
    "DiffusionCalibCacheLoaderConfig",
    "DiffusionCalibDataset",
    "DiffusionConcatCacheAction",
    "DiffusionCalibCacheLoader",
]


@configclass
@dataclass(kw_only=True)
class DiffusionCalibCacheLoaderConfig(BaseDataLoaderConfig):
    """Configuration for collecting calibration dataset for quantization.

    Args:
        data (`str`):
            Dataset name.
        num_samples (`int`):
            Number of dataset samples.
        batch_size (`int`):
            Batch size when loading dataset.
        path (`str`):
            Path to the dataset directory.
        num_workers (`int`):
            Number of DataLoader worker processes. Zero by default, which is not the usual
            tradeoff: a worker is forked, so it inherits the rank's weights copy-on-write, and
            every calibration pass that folds a scale or subtracts a branch residual writes to
            those pages -- privatizing them in each worker, once per rank. The bill is the
            model size times workers times ranks, and it is paid in host memory that the run
            needs for activations. What is given up is small in exchange: calibration samples
            are cached tensors read from disk, not decoded images.
        offload_layers (`bool`):
            Whether to keep the model on the host and bring one layer at a time to the device.
            Calibration replays a block on what the block before it produced and quantizes it
            from its own cached input, so only the layer being worked on has to be resident.
            Off by default: it costs a transfer per layer per pass, which is worth paying only
            when the model would otherwise not fit.
        weight_store_checkpoint (`str`):
            Directory holding the denoiser's original safetensors shards. Set together with
            ``weight_store_scratch`` to keep weights on disk between layer visits: parameters
            become memory-mapped views, a mutated layer is written to the scratch overlay
            after its visit and mapped back, so a rank's private weight memory is one block
            rather than one model. Requires ``offload_layers``.
        weight_store_scratch (`str`):
            Directory for the store's per-stage overlays. Its stage subdirectories are
            cleared at the start of a run; nothing else in it is touched.
    """

    path: str
    num_workers: int = 0
    weight_store_checkpoint: str = ""
    weight_store_scratch: str = ""
    # Off by default: the controlled A/B on boogu measured no drift improvement from replaying
    # (9.470% vs 9.369% last-block input drift) at about +20% calibration time, so the switch
    # stays available for models where the sequential gap turns out to matter.
    replay_quantized: bool = False
    smooth_num_samples: int = -1
    sample_sharding: bool = False
    offload_layers: bool = False
    apply_on_device: bool = True
    element_batch_size: int = -1
    element_size: int = -1
    sample_size: int = -1

    def build_dataset(self) -> "DiffusionCalibDataset":
        """Build the calibration dataset."""
        return DiffusionCalibDataset(self.path, num_samples=self.num_samples)

    def get_sample_path(self, index: int = 0) -> str:
        root = os.path.join(self.path, "caches") if os.path.isdir(os.path.join(self.path, "caches")) else self.path
        paths = sorted(os.path.join(root, name) for name in os.listdir(root) if name.endswith(".pt"))
        if not paths:
            raise FileNotFoundError(f"No calibration samples found in {self.path}")
        return paths[index]

    def load_sample(self, index: int = 0, *, map_location=None) -> dict[str, tp.Any]:
        return torch.load(self.get_sample_path(index), map_location=map_location, weights_only=False)

    def build_loader(self) -> "DiffusionCalibCacheLoader":
        """Build the data loader."""
        return DiffusionCalibCacheLoader(self)


def _build_tensor_cache(spec: CachedActivation) -> TensorCache:
    if spec.channels_dim is None:
        return TensorCache()
    if spec.linear_reshape:
        return TensorCache(channels_dim=spec.channels_dim, reshape=LinearReshapeFn())
    return TensorCache(channels_dim=spec.channels_dim)


def _build_tensors_cache(
    spec: tp.Mapping[str, CachedActivation] | CachedActivation | None,
) -> TensorsCache | TensorCache | None:
    if spec is None:
        return None
    if isinstance(spec, CachedActivation):
        return _build_tensor_cache(spec)
    return TensorsCache(OrderedDict((name, _build_tensor_cache(s)) for name, s in spec.items()))


def _build_io_cache(layout: ActivationCacheLayout) -> IOTensorsCache:
    return IOTensorsCache(
        inputs=_build_tensors_cache(layout.inputs),
        outputs=_build_tensors_cache(layout.outputs),
    )


class DiffusionCalibDataset(DiffusionDataset):
    def __init__(self, path: str, num_samples: int = -1, seed: int = 0) -> None:
        super().__init__(path, num_samples=num_samples, seed=seed, ext=".pt")
        data = [torch.load(path) for path in self.filepaths]
        random.Random(seed).shuffle(data)
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> dict[str, tp.Any]:
        return self.data[idx]


class DiffusionConcatCacheAction(ConcatCacheAction):
    def _filter_none_tensors(self, tensors: dict[int | str, torch.Tensor]) -> dict[int | str, torch.Tensor]:
        """Remove None/MISSING entries from tensors dict (leaves cache.tensors untouched)."""
        return {k: v for k, v in tensors.items() if v is not None and not isinstance(v, _MISSING_TYPE)}

    @staticmethod
    def _resolve_deferred_channels(tensors: dict[int | str, torch.Tensor], cache: TensorsCache) -> None:
        """Settle the layout of the named streams whose plugin left it to the first tensor.

        The same stream reaches attention as a sequence in one model and as an image in another,
        and the model cannot always say which in advance, so the first tensor decides. A later
        one of another rank cannot be concatenated onto it and fails when it is cached.
        """
        for key, tensor_cache in cache.tensors.items():
            if not isinstance(key, str) or tensor_cache.channels_dim is not None:
                continue
            tensor = tensors.get(key, None)
            if not torch.is_tensor(tensor):
                continue
            channels_dim = 1 if tensor.dim() == 4 else -1
            tensor_cache.channels_dim = channels_dim
            tensor_cache.reshape = LinearReshapeFn() if channels_dim == -1 else AttentionInputReshapeFn(channels_dim)

    def apply(
        self,
        name: str,
        module: nn.Module,
        tensors: dict[int | str, torch.Tensor],
        cache: TensorsCache,
    ) -> None:
        # Recorded against the real cache: the filtered copy below is thrown away, and which
        # streams were one object has to outlive it.
        self._record_shared_tensors(tensors, cache)
        filtered = self._filter_none_tensors(tensors)
        filtered_cache = TensorsCache(OrderedDict((k, v) for k, v in cache.tensors.items() if k in filtered))
        return super().apply(name, module, filtered, filtered_cache)

    def info(
        self,
        name: str,
        module: nn.Module,
        tensors: dict[int | str, torch.Tensor],
        cache: TensorsCache,
    ) -> None:
        self._resolve_deferred_channels(tensors, cache)
        self._record_shared_tensors(tensors, cache)
        filtered = self._filter_none_tensors(tensors)
        filtered_cache = TensorsCache(OrderedDict((k, v) for k, v in cache.tensors.items() if k in filtered))
        return super().info(name, module, filtered, filtered_cache)


class DiffusionCalibCacheLoader(BaseCalibCacheLoader):
    config: DiffusionCalibCacheLoaderConfig
    dataset: DiffusionCalibDataset

    def __init__(self, config: DiffusionCalibCacheLoaderConfig) -> None:
        """Initialize the cache for the diffusion calibration dataset.

        Args:
            config (`DiffusionCalibCacheLoaderConfig`):
                Configuration for the calibration cache loader.
        """
        super().__init__(dataset=config.build_dataset(), batch_size=config.batch_size)
        self.batch_size = min(config.batch_size, len(self.dataset))
        self.config = config

    @staticmethod
    def _expand_singleton_batch_tensors(data: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Expand shared batch-1 conditioning tensors to match the latent batch."""
        input_args = data.get("input_args", [])
        if not input_args or not torch.is_tensor(input_args[0]) or input_args[0].ndim == 0:
            return data
        batch_size = input_args[0].shape[0]
        if batch_size <= 1:
            return data

        def expand(x: tp.Any) -> tp.Any:
            if torch.is_tensor(x) and x.ndim > 0 and x.shape[0] == 1:
                return x.expand(batch_size, *x.shape[1:])
            return x

        def visit(x: tp.Any) -> tp.Any:
            if isinstance(x, dict):
                return {k: visit(v) for k, v in x.items()}
            if isinstance(x, list):
                return [visit(v) for v in x]
            if isinstance(x, tuple):
                return tuple(visit(v) for v in x)
            return expand(x)

        return visit(data)

    def _init_cache(self, name: str, module: nn.Module) -> IOTensorsCache:
        """Initialize cache.

        A linear layer or a convolution says everything about its own activations. Anything a
        calibration pass replays whole - an attention, a block - reads several named streams,
        which only the plugin that declares the module can name.

        Args:
            name (`str`):
                Module name.
            module (`nn.Module`):
                Module.

        Returns:
            `IOTensorsCache`:
                Cache for inputs and outputs.
        """
        layout = model_plugin_registry.activation_cache_layout(module)
        if layout is None:
            return super()._init_cache(name, module)
        return _build_io_cache(layout)

    def iter_samples(
        self,
        sample_rank: int = 0,
        sample_world_size: int = 1,
    ) -> tp.Generator[ModuleForwardInput, None, None]:
        dataset = self.dataset
        if sample_world_size > 1:
            if sample_rank < 0 or sample_rank >= sample_world_size:
                raise ValueError(f"sample_rank must be in [0, {sample_world_size}), got {sample_rank}")
            dataset = torch.utils.data.Subset(dataset, range(sample_rank, len(dataset), sample_world_size))
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=self.config.num_workers,
            collate_fn=tree_collate,
        )
        for data in dataloader:
            data = self._expand_singleton_batch_tensors(data)
            yield ModuleForwardInput(args=data["input_args"], kwargs=data["input_kwargs"])

    @staticmethod
    def _detached(value: tp.Any) -> tp.Any:
        if torch.is_tensor(value):
            return value.detach().cpu()
        if isinstance(value, tuple):
            return tuple(item.detach().cpu() if torch.is_tensor(item) else item for item in value)
        return value

    @classmethod
    def _save_argument(cls, value: tp.Any, source: CachedArgument, save_all: bool) -> tp.Any:
        """Record one block argument according to where the replay will get it from."""
        if isinstance(value, _MISSING_TYPE):
            return MISSING
        if value is None:
            # A streamed or carried argument the block was not given stays absent; a live one is
            # supplied at replay time, so it is left for the caller to fill in.
            return MISSING if source is CachedArgument.LIVE else None
        if source is CachedArgument.CARRIED:
            return cls._detached(value)
        if source is CachedArgument.LIVE:
            return cls._detached(value) if save_all else value
        return cls._detached(value) if save_all else MISSING

    @staticmethod
    def _take_argument(args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any], name: str, index: int) -> tp.Any:
        if name in kwargs:
            return kwargs.pop(name)
        return args[index] if len(args) > index else None

    @staticmethod
    def _assert_nothing_was_dropped(
        m: nn.Module,
        args: tuple[tp.Any, ...],
        original_kwargs: frozenset[str],
        converted: ModuleForwardInput,
        layout: tp.Any,
    ) -> None:
        """Refuse to replay a block on fewer arguments than it was called with.

        The reconstruction above trusts the layout to list the block's leading positional
        parameters in order. That is true of every layout today and nothing enforces it, so this
        does -- by counting rather than by reading the layout, which is the thing under suspicion.

        A dropped argument is not a crash unless the block happens to require it. When it has a
        default -- and ``image_rotary_emb`` has one on the Flux, Flux2 and QwenImage blocks -- the
        replay silently runs the block without it, every calibration measurement is taken on a
        block in a configuration it will never be in at inference, and the checkpoint that comes
        out is calibrated for a model that does not exist. Nothing downstream can detect that.
        Failing here is the whole point: loud and wrong beats quiet and wrong.
        """
        missing_positional = len(args) - len(converted.args)
        # A layout may name an argument that arrived as a keyword, which moves it into a
        # positional slot; that is a legitimate move and not a loss.
        relocated = {name for name, _ in layout.args}
        missing_keyword = original_kwargs - set(converted.kwargs) - relocated
        if missing_positional <= 0 and not missing_keyword:
            return
        raise RuntimeError(
            f"replaying {type(m).__name__} would drop "
            + ", ".join(
                filter(
                    None,
                    (
                        f"{missing_positional} positional argument(s)" if missing_positional > 0 else "",
                        f"keyword argument(s) {sorted(missing_keyword)}" if missing_keyword else "",
                    ),
                )
            )
            + f" -- its block replay layout declares {[name for name, _ in layout.args]}, which does not "
            "account for how it is called. Calibrating on a call the block never receives would go "
            "unnoticed, so it is refused."
        )

    def _convert_layer_inputs(
        self, m: nn.Module, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any], save_all: bool = False
    ) -> ModuleForwardInput:
        """Convert layer inputs to module forward input.

        A block is replayed positionally, in the order its plugin declares, so that the block
        after it can be fed what this one produced.

        Args:
            m (`nn.Module`):
                Layer.
            args (`tuple[Any, ...]`):
                Layer input arguments.
            kwargs (`dict[str, Any]`):
                Layer input keyword arguments.
            save_all (`bool`, *optional*, defaults to `False`):
                Whether to save all inputs.

        Returns:
            `ModuleForwardInput`:
                Module forward input.
        """
        kwargs = {k: v for k, v in kwargs.items()}  # noqa: C416
        if "res_hidden_states_tuple" in kwargs:
            kwargs["res_hidden_states_tuple"] = None
        assert "hidden_states" not in kwargs or not args, f"Invalid args: {args}"
        original_kwargs = frozenset(kwargs)
        layout = model_plugin_registry.block_replay_layout(m)
        if layout is None:
            hidden_states = self._take_argument(args, kwargs, "hidden_states", 0)
            return ModuleForwardInput(
                args=[self._detached(hidden_states) if save_all else MISSING, *args[1:]], kwargs=kwargs
            )
        converted = ModuleForwardInput(
            args=[
                self._save_argument(self._take_argument(args, kwargs, name, index), source, save_all)
                for index, (name, source) in enumerate(layout.args)
            ]
            # A block whose signature is longer than its layout still has to be called with the
            # rest of it. The layout names the arguments the replay has to *source* -- the streams
            # it threads from one block to the next -- not every argument the block takes; a
            # rotary embedding table computed once before the stack and handed down positionally
            # is neither streamed nor live, it is simply passed through. Dropping it is how a
            # required argument goes missing at replay, which is at least loud. An argument with a
            # default disappears silently and the block calibrates against something it will never
            # be called with, which is worse.
            #
            # The tail is taken from where the layout stops, which is the same assumption the
            # indexing above already makes: a layout lists the block's leading positional
            # parameters, in order.
            + [self._save_argument(value, CachedArgument.CARRIED, save_all) for value in args[len(layout.args) :]],
            kwargs=kwargs,
        )
        self._assert_nothing_was_dropped(m, args, original_kwargs, converted, layout)
        return converted

    def _convert_layer_outputs(self, m: nn.Module, outputs: tp.Any) -> dict[str | int, tp.Any]:
        """Convert layer outputs to dictionary for updating the next layer inputs.

        Args:
            m (`nn.Module`):
                Layer.
            outputs (`Any`):
                Layer outputs.

        Returns:
            `dict[str | int, Any]`:
                Dictionary for updating the next layer inputs.
        """
        layout = model_plugin_registry.block_replay_layout(m)
        if layout is None:
            return super()._convert_layer_outputs(m, outputs)
        if torch.is_tensor(outputs):
            # A block that returns one tensor returns the stream it was handed.
            return {layout.argument_index(layout.streamed_argument()): outputs.detach().cpu()}
        assert isinstance(outputs, tuple) and len(outputs) == len(layout.outputs)
        return {
            layout.argument_index(name): value.detach().cpu()
            for name, value in zip(layout.outputs, outputs, strict=True)
            if value is not None
        }

    def iter_layer_activations(  # noqa: C901
        self,
        model: nn.Module | DiffusionModelStruct,
        *args,
        needs_inputs_fn: tp.Callable[[str, nn.Module], bool],
        needs_outputs_fn: tp.Callable[[str, nn.Module], bool] | None = None,
        action: CacheAction | None = None,
        skip_pre_modules: bool = True,
        skip_post_modules: bool = True,
        replay_after_yield: bool = False,
        **kwargs,
    ) -> tp.Generator[
        tuple[
            str,
            tuple[
                DiffusionBlockStruct | nn.Module,
                dict[str, IOTensorsCache],
                dict[str, tp.Any],
            ],
        ],
        None,
        None,
    ]:
        """Iterate over model activations in layers.

        Args:
            model (`nn.Module`):
                Model.
            action (`CacheAction`):
                Action for caching activations.
            needs_inputs_fn (`Callable[[str, nn.Module], bool]` or `bool` or `None`, *optional*, defaults to `True`):
                Function for determining whether to cache inputs for a module given its name and itself.
            needs_outputs_fn (`Callable[[str, nn.Module], bool]` or `bool` or `None`, *optional*, defaults to `None`):
                Function for determining whether to cache outputs for a module given its name and itself.
            *args: Arguments for ``iter_samples``.
            **kwargs: Keyword arguments for ``iter_samples``.

        Yields:
            Generator[
                tuple[str, tuple[DiffusionBlockStruct | nn.Module, dict[str, IOTensorsCache], dict[str, tp.Any]]],
                None,
                None
            ]:
                Generator of tuple of
                    - layer name
                    - a tuple of
                        - layer itself
                        - inputs and outputs cache of each module in the layer
                        - layer input arguments
        """
        if not isinstance(model, DiffusionModelStruct):
            model_struct = DiffusionModelStruct.construct(model)
        else:
            model_struct = model
            model = model_struct.module
        assert isinstance(model_struct, DiffusionModelStruct)
        assert isinstance(model, nn.Module)
        action = DiffusionConcatCacheAction("cpu") if action is None else action
        layers, layer_structs, recomputes, use_prev_layer_outputs = model_struct.get_iter_layer_activations_args(
            skip_pre_modules=skip_pre_modules,
            skip_post_modules=skip_post_modules,
            **self.dataset[0]["input_kwargs"],
        )
        for layer_idx, (layer_name, (layer, layer_cache, layer_inputs)) in enumerate(
            self._iter_layer_activations(
                model,
                *args,
                action=action,
                layers=layers,
                needs_inputs_fn=needs_inputs_fn,
                needs_outputs_fn=needs_outputs_fn,
                recomputes=recomputes,
                use_prev_layer_outputs=use_prev_layer_outputs,
                replay_after_yield=replay_after_yield,
                **kwargs,
            )
        ):
            layer_kwargs = {k: v for k, v in layer_inputs[0].kwargs.items()}  # noqa: C416
            # What is left is the settings the whole batch shares, which a replay can reuse.
            # The activations of one recorded call cannot be, so the block's plugin names them.
            replay = model_plugin_registry.block_replay_layout(layer) or DEFAULT_BLOCK_REPLAY_LAYOUT
            for name in replay.activation_kwargs:
                layer_kwargs.pop(name, None)
            layer_struct = layer_structs[layer_idx]
            if isinstance(layer_struct, DiffusionBlockStruct):
                assert layer_struct.name == layer_name
                assert layer is layer_struct.module
                # Only one module of each group that shares an input was hooked, so publish its
                # cache under every member's name as well.
                for group in unite_shared_inputs(iter_projection_groups(layer_struct)):
                    cache = layer_cache.get(group.input_cache_name, None)
                    if cache is None:
                        continue
                    for module_name in group.module_names:
                        layer_cache.setdefault(module_name, cache)
            yield layer_name, (layer_struct, layer_cache, layer_kwargs)
