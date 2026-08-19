# -*- coding: utf-8 -*-
"""Common utilities for collecting data."""

import inspect
import typing as tp

import torch
import torch.nn as nn

from deepcompressor.utils.common import tree_map, tree_split

from ...models import model_plugin_registry

__all__ = ["CollectHook"]


class CollectHook:
    """Record each call of a denoiser as one calibration sample per batch element.

    A sample is replayed later against one block at a time, so it is stored in the shape the
    denoiser is called in: one positional argument and the rest by keyword. Which argument that
    is, and which of the others arrive once for the whole batch, is what the model's plugin
    says; everything else here is the same for every model.
    """

    def __init__(self, caches: list[dict[str, tp.Any]] = None, zero_redundancy: bool = False) -> None:
        self.caches = [] if caches is None else caches
        self.zero_redundancy = zero_redundancy

    @staticmethod
    def _broadcast_to_batch(value: tp.Any, leading: torch.Tensor) -> torch.Tensor:
        """Give an argument that arrived once for the batch one entry per sample."""
        if not torch.is_tensor(value):
            is_mps = leading.device.type == "mps"
            if isinstance(value, float):
                dtype = torch.float32 if is_mps else torch.float64
            else:
                dtype = torch.int32 if is_mps else torch.int64
            value = torch.tensor([value], dtype=dtype, device=leading.device)
        elif value.ndim == 0:
            value = value[None].to(leading.device)
        # Compatible with ONNX and Core ML, unlike repeating.
        return value.expand(leading.shape[0])

    def __call__(
        self,
        module: nn.Module,
        input_args: tuple[torch.Tensor, ...],
        input_kwargs: dict[str, tp.Any],
        output: tuple[torch.Tensor, ...],
    ) -> tp.Any:
        signature = inspect.signature(module.forward)
        arguments = signature.bind(*input_args, **input_kwargs).arguments
        input_kwargs.update({k: v for k, v in arguments.items() if k not in input_kwargs})

        layout = model_plugin_registry.denoiser_call_layout(module)
        if layout.leading_argument not in input_kwargs:
            raise ValueError(
                f"{type(module).__name__} was not called with {layout.leading_argument!r}, "
                "which is the argument its calibration samples are recorded against"
            )
        leading = input_kwargs.pop(layout.leading_argument)
        for name in layout.per_batch_arguments:
            if name in input_kwargs:
                input_kwargs[name] = self._broadcast_to_batch(input_kwargs[name], leading)

        cache = tree_map(
            lambda x: x.cpu(), {"input_args": [leading], "input_kwargs": input_kwargs, "outputs": output}
        )
        split_cache = tree_split(cache)
        if self.zero_redundancy:
            for sample in split_cache:
                model_plugin_registry.trim_calib_sample(module, sample)
        self.caches.extend(split_cache)
