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
from diffusers.models.attention import JointTransformerBlock
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_flux import (
    FluxAttention,
    FluxSingleTransformerBlock,
    FluxTransformerBlock,
)
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

try:
    from diffusers.models.transformers.transformer_flux2 import (
        Flux2Attention,
        Flux2SingleTransformerBlock,
        Flux2TransformerBlock,
    )
except ImportError:
    Flux2Attention = None
    Flux2SingleTransformerBlock = None
    Flux2TransformerBlock = None

try:
    from diffusers.models.transformers.transformer_wan import WanAttention, WanTransformerBlock
except ImportError:
    WanAttention = None
    WanTransformerBlock = None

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

from deepcompressor.app.diffusion.nn.struct import DiffusionBlockStruct, DiffusionModelStruct
from deepcompressor.app.diffusion.dataset.base import DiffusionDataset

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
            Number of workers for data loading.
    """

    path: str
    num_workers: int = 8
    smooth_num_samples: int = -1
    sample_sharding: bool = False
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

    def apply(
        self,
        name: str,
        module: nn.Module,
        tensors: dict[int | str, torch.Tensor],
        cache: TensorsCache,
    ) -> None:
        filtered = self._filter_none_tensors(tensors)
        filtered_cache = TensorsCache(OrderedDict(
            (k, v) for k, v in cache.tensors.items() if k in filtered
        ))
        return super().apply(name, module, filtered, filtered_cache)

    def info(
        self,
        name: str,
        module: nn.Module,
        tensors: dict[int | str, torch.Tensor],
        cache: TensorsCache,
    ) -> None:
        _attn_types = [Attention]
        _attn_types.append(FluxAttention)
        if WanAttention is not None:
            _attn_types.append(WanAttention)
        if Flux2Attention is not None:
            _attn_types.append(Flux2Attention)
        if isinstance(module, tuple(_attn_types)):
            encoder_hidden_states = tensors.get("encoder_hidden_states", None)
            if encoder_hidden_states is not None:
                encoder_hidden_states_cache = cache.tensors["encoder_hidden_states"]
                encoder_channels_dim = 1 if encoder_hidden_states.dim() == 4 else -1
                if encoder_hidden_states_cache.channels_dim is None:
                    encoder_hidden_states_cache.channels_dim = encoder_channels_dim
                    if encoder_channels_dim == -1:
                        encoder_hidden_states_cache.reshape = LinearReshapeFn()
                    else:
                        encoder_hidden_states_cache.reshape = AttentionInputReshapeFn(encoder_channels_dim)
                else:
                    assert encoder_hidden_states_cache.channels_dim == encoder_channels_dim
            hidden_states = tensors.get("hidden_states", None)
            if hidden_states is not None:
                hidden_states_cache = cache.tensors["hidden_states"]
                channels_dim = 1 if hidden_states.dim() == 4 else -1
                if hidden_states_cache.channels_dim is None:
                    hidden_states_cache.channels_dim = channels_dim
                    if channels_dim == -1:
                        hidden_states_cache.reshape = LinearReshapeFn()
                    else:
                        hidden_states_cache.reshape = AttentionInputReshapeFn(channels_dim)
                else:
                    assert hidden_states_cache.channels_dim == channels_dim
        filtered = self._filter_none_tensors(tensors)
        filtered_cache = TensorsCache(OrderedDict(
            (k, v) for k, v in cache.tensors.items() if k in filtered
        ))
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

        Args:
            name (`str`):
                Module name.
            module (`nn.Module`):
                Module.

        Returns:
            `IOTensorsCache`:
                Cache for inputs and outputs.
        """
        _is_flux2_single = Flux2SingleTransformerBlock is not None and isinstance(module, Flux2SingleTransformerBlock)
        if _is_flux2_single:
            return IOTensorsCache(
                inputs=TensorsCache(
                    OrderedDict(
                        hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                        encoder_hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                        temb_mod=TensorCache(channels_dim=1, reshape=LinearReshapeFn()),
                    )
                ),
                outputs=TensorsCache(
                    OrderedDict(
                        encoder_hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                        hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                    )
                ),
            )
        if isinstance(module, FluxSingleTransformerBlock):
            return IOTensorsCache(
                inputs=TensorsCache(
                    OrderedDict(
                        hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                        encoder_hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                        temb=TensorCache(channels_dim=1, reshape=LinearReshapeFn()),
                    )
                ),
                outputs=TensorsCache(
                    OrderedDict(
                        encoder_hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                        hidden_states=TensorCache(channels_dim=-1, reshape=LinearReshapeFn()),
                    )
                ),
            )
        _is_flux2_attn = Flux2Attention is not None and isinstance(module, Flux2Attention)
        if isinstance(module, FluxAttention) or _is_flux2_attn:
            return IOTensorsCache(
                inputs=TensorsCache(
                    OrderedDict(
                        hidden_states=TensorCache(),
                        encoder_hidden_states=TensorCache(),
                    ),
                ),
                outputs=TensorCache(),
            )
        elif WanAttention is not None and isinstance(module, WanAttention):
            # WanAttention: cache both hidden_states and encoder_hidden_states
            # For cross-attention, we need both inputs
            # hidden_states shape: [batch, seq_len, hidden_dim], channels_dim=-1
            return IOTensorsCache(
                inputs=TensorsCache(
                    OrderedDict(
                        hidden_states=TensorCache(channels_dim=-1),
                        encoder_hidden_states=TensorCache(channels_dim=-1),
                    ),
                ),
                outputs=TensorCache(channels_dim=-1),
            )
        elif isinstance(module, Attention):
            return IOTensorsCache(
                inputs=TensorsCache(
                    OrderedDict(
                        hidden_states=TensorCache(channels_dim=None),
                        encoder_hidden_states=TensorCache(channels_dim=None),
                    ),
                ),
                outputs=TensorCache(channels_dim=None),
            )
        else:
            return super()._init_cache(name, module)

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

    def _convert_layer_inputs(
        self, m: nn.Module, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any], save_all: bool = False
    ) -> ModuleForwardInput:
        """Convert layer inputs to module forward input.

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
        if "hidden_states" in kwargs:
            hidden_states = kwargs.pop("hidden_states")
            assert len(args) == 0, f"Invalid args: {args}"
        else:
            hidden_states = args[0]
        block_types = (FluxTransformerBlock, JointTransformerBlock, FluxSingleTransformerBlock, QwenImageTransformerBlock)
        if Flux2TransformerBlock is not None:
            block_types = block_types + (Flux2TransformerBlock,)
        if Flux2SingleTransformerBlock is not None:
            block_types = block_types + (Flux2SingleTransformerBlock,)
        if WanTransformerBlock is not None:
            block_types = block_types + (WanTransformerBlock,)
        if isinstance(m, block_types):
            if "encoder_hidden_states" in kwargs:
                encoder_hidden_states = kwargs.pop("encoder_hidden_states")
            else:
                encoder_hidden_states = args[1]

            # WanTransformerBlock needs temb and rotary_emb
            if WanTransformerBlock is not None and isinstance(m, WanTransformerBlock):
                # Extract temb and rotary_emb from args or kwargs
                if "temb" in kwargs:
                    temb = kwargs.pop("temb")
                else:
                    temb = args[2] if len(args) > 2 else None

                if "rotary_emb" in kwargs:
                    rotary_emb = kwargs.pop("rotary_emb")
                else:
                    rotary_emb = args[3] if len(args) > 3 else None

                # Process rotary_emb: it's a tuple of (cos, sin) tensors
                if rotary_emb is not None and save_all:
                    rotary_emb_cpu = tuple(t.detach().cpu() for t in rotary_emb)
                else:
                    rotary_emb_cpu = rotary_emb if rotary_emb is not None else MISSING

                # IMPORTANT: For WanTransformerBlock, encoder_hidden_states is shared across blocks
                # We need to save it on the first call (save_all=True) and reuse it later
                # Don't use MISSING for encoder_hidden_states as it's not updated by previous layer outputs
                if isinstance(encoder_hidden_states, _MISSING_TYPE):
                    # If it's MISSING, keep it as MISSING (will be filtered in unpack)
                    encoder_hidden_states_save = MISSING
                else:
                    # Save the actual tensor (even when save_all=False)
                    encoder_hidden_states_save = encoder_hidden_states.detach().cpu() if encoder_hidden_states is not None else None

                return ModuleForwardInput(
                    args=[
                        hidden_states.detach().cpu() if save_all else MISSING,
                        encoder_hidden_states_save,
                        temb.detach().cpu() if (save_all and temb is not None) else (temb if temb is not None else MISSING),
                        rotary_emb_cpu,
                    ],
                    kwargs=kwargs,
                )
            else:
                if encoder_hidden_states is not None:
                    enc_save = encoder_hidden_states.detach().cpu() if save_all else MISSING
                else:
                    enc_save = None
                return ModuleForwardInput(
                    args=[
                        hidden_states.detach().cpu() if save_all else MISSING,
                        enc_save,
                    ],
                    kwargs=kwargs,
                )
        else:
            return ModuleForwardInput(
                args=[hidden_states.detach().cpu() if save_all else MISSING, *args[1:]], kwargs=kwargs
            )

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
        # Blocks that only return hidden_states (single tensor, not a tuple)
        _single_output_types = []
        if WanTransformerBlock is not None:
            _single_output_types.append(WanTransformerBlock)
        if _single_output_types and isinstance(m, tuple(_single_output_types)):
            assert isinstance(outputs, torch.Tensor)
            return {0: outputs.detach().cpu()}

        # Blocks that may return (encoder_hidden_states, hidden_states) tuple or just hidden_states
        block_types = (FluxTransformerBlock, JointTransformerBlock, FluxSingleTransformerBlock, QwenImageTransformerBlock)
        if Flux2TransformerBlock is not None:
            block_types = block_types + (Flux2TransformerBlock,)
        if Flux2SingleTransformerBlock is not None:
            block_types = block_types + (Flux2SingleTransformerBlock,)
        if isinstance(m, block_types):
            if isinstance(outputs, torch.Tensor):
                return {0: outputs.detach().cpu()}
            assert isinstance(outputs, tuple) and len(outputs) == 2
            encoder_hidden_states, hidden_states = outputs
            result = {0: hidden_states.detach().cpu()}
            if encoder_hidden_states is not None:
                result[1] = encoder_hidden_states.detach().cpu()
            return result
        else:
            return super()._convert_layer_outputs(m, outputs)

    def iter_layer_activations(  # noqa: C901
        self,
        model: nn.Module | DiffusionModelStruct,
        *args,
        needs_inputs_fn: tp.Callable[[str, nn.Module], bool],
        needs_outputs_fn: tp.Callable[[str, nn.Module], bool] | None = None,
        action: CacheAction | None = None,
        skip_pre_modules: bool = True,
        skip_post_modules: bool = True,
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
                **kwargs,
            )
        ):
            layer_kwargs = {k: v for k, v in layer_inputs[0].kwargs.items()}  # noqa: C416
            layer_kwargs.pop("hidden_states", None)
            layer_kwargs.pop("encoder_hidden_states", None)
            layer_kwargs.pop("temb", None)
            layer_kwargs.pop("temb_mod", None)
            layer_struct = layer_structs[layer_idx]
            if isinstance(layer_struct, DiffusionBlockStruct):
                assert layer_struct.name == layer_name
                assert layer is layer_struct.module
                for transformer_block_struct in layer_struct.iter_transformer_block_structs():
                    for attn_struct in transformer_block_struct.iter_attention_structs():
                        if attn_struct.q_proj_name in layer_cache:
                            if not attn_struct.is_cross_attn():
                                # Self-attention: Q/K/V share hidden_states input
                                cache = layer_cache[attn_struct.q_proj_name]
                                layer_cache[attn_struct.k_proj_name] = cache
                                layer_cache[attn_struct.v_proj_name] = cache
                        # For WanAttention cross-attention, K/V use k_proj_name cache
                        if attn_struct.k_proj_name in layer_cache and attn_struct.is_cross_attn():
                            # Cross-attention (WanAttention): K/V share encoder_hidden_states input
                            cache = layer_cache[attn_struct.k_proj_name]
                            layer_cache[attn_struct.v_proj_name] = cache
                        if attn_struct.add_k_proj_name in layer_cache:
                            assert not attn_struct.is_self_attn()
                            cache = layer_cache[attn_struct.add_k_proj_name]
                            layer_cache[attn_struct.add_v_proj_name] = cache
                            if attn_struct.is_joint_attn():
                                layer_cache[attn_struct.add_q_proj_name] = cache
                    ffn_struct = transformer_block_struct.ffn_struct
                    num_experts = ffn_struct.config.num_experts
                    if ffn_struct is not None and num_experts > 1:
                        for expert_idx in range(num_experts):
                            if ffn_struct.up_proj_names[expert_idx] in layer_cache:
                                cache = layer_cache[ffn_struct.up_proj_names[expert_idx]]
                                for up_proj_name in ffn_struct.up_proj_names[expert_idx::num_experts]:
                                    layer_cache[up_proj_name] = cache
                            if ffn_struct.down_proj_names[expert_idx] in layer_cache:
                                cache = layer_cache[ffn_struct.down_proj_names[expert_idx]]
                                for down_proj_name in ffn_struct.down_proj_names[expert_idx::num_experts]:
                                    layer_cache[down_proj_name] = cache
            yield layer_name, (layer_struct, layer_cache, layer_kwargs)
