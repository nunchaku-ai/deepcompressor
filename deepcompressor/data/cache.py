# -*- coding: utf-8 -*-
"""Activation cache module."""

import math
import typing as tp
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

from ..utils.common import tree_map
from .utils.reshape import ReshapeFn

__all__ = ["TensorCache", "TensorsCache", "IOTensorsCache"]


@dataclass
class ModuleForwardInput:
    """Module forward input."""

    args: list[tp.Any] = field(default_factory=list)
    kwargs: dict[str, tp.Any] = field(default_factory=dict)

    def to(self, device: torch.device | str) -> "ModuleForwardInput":
        """Move input to device.

        Args:
            device (`torch.device` or `str`):
                Device.

        Returns:
            `ModuleForwardInput`:
                Module forward input.
        """
        return ModuleForwardInput(
            args=tree_map(lambda x: x.to(device=device), self.args),
            kwargs=tree_map(lambda x: x.to(device=device), self.kwargs),
        )

    def update(self, x: dict[str | int, tp.Any] | None = None) -> "ModuleForwardInput":
        """Return a new ModuleForwardInput with updated values.

        Args:
            x (`dict[str | int, tp.Any]` or `None`, *optional*, defaults to `None`):
                Values to update.

        Returns:
            `ModuleForwardInput`:
                Module forward input.
        """
        args, kwargs = tree_map(lambda x: x, self.args), tree_map(lambda x: x, self.kwargs)
        if x is not None:
            for k, v in x.items():
                if isinstance(k, int):
                    args[k] = v
                else:
                    kwargs[k] = v
        return ModuleForwardInput(args=args, kwargs=kwargs)


@dataclass
class TensorCache:
    """Tensor cache.

    Args:
        data (`list[torch.Tensor]`):
            Cached tensors.
        channels_dim (`int`, *optional*, defaults to `1`):
            Channels dimension.
        reshape (`ReshapeFn`, *optional*, defaults to `ReshapeFn()`):
            Function for reshaping inputs to 2-dimension used for GEMM.

        num_cached (`int`, *optional*, defaults to `0`):
            Number of cached tensors.
        num_total (`int`, *optional*, defaults to `0`):
            Number of total tensors.
        num_samples (`int`, *optional*, defaults to `0`):
            Number of samples.
        orig_device (`torch.device` or `str`, *optional*, defaults to `torch.device("cpu")`):
            Original device.
    """

    data: list[torch.Tensor] = field(default_factory=list)
    channels_dim: int | None = None
    reshape: ReshapeFn = ReshapeFn()

    num_cached: int = 0
    num_total: int = 0
    num_samples: int = 0
    orig_device: torch.device | str = torch.device("cpu")

    def clear(self):
        """Clear cached tensors."""
        self.data.clear()
        self.num_cached = 0

    def get_factory_kwargs(self, **kwargs) -> dict[str, tp.Any]:
        """Get factory kwargs."""
        kwargs.setdefault("channels_dim", self.channels_dim)
        kwargs.setdefault("reshape", self.reshape)
        kwargs.setdefault("num_cached", self.num_cached)
        kwargs.setdefault("num_total", self.num_total)
        kwargs.setdefault("orig_device", self.orig_device)
        return kwargs

    def get_standardized_data(self, reshape: bool = False) -> list[torch.Tensor]:
        """Get standardized data, i.e., flatten dimensions before `channels_dim`.

        Args:
            reshape (`bool`, *optional*, defaults to `False`):
                Whether to apply reshape function.

        Returns:
            `list[torch.Tensor]`:
                Standardized data.
        """
        if reshape:
            return [self.reshape(x.view(-1, *x.shape[self.channels_dim :])) for x in self.data]
        else:
            return [x.view(-1, *x.shape[self.channels_dim :]) for x in self.data]

    def repartition(
        self,
        max_batch_size: int,
        max_size: int,
        standardize: bool,
        reshape: bool,
        samplewise: bool = False,
    ) -> "TensorCache":
        """Relocate data based on the maximum batch size and size.

        Args:
            max_batch_size (`int`):
                Maximum batch size.
            max_size (`int`):
                Maximum size.
            standardize (`bool`):
                Whether to standardize data, i.e., flatten dimensions before `channels_dim`.
            reshape (`bool`):
                Whether to apply reshape function.

        Returns:
            `TensorCache`:
                Tensor cache.
        """
        assert len(self.data) > 0, "No data to relocate."
        assert max_batch_size != 0, "max_batch_size must be non-zero."
        assert max_size != 0, "max_size must be non-zero."
        assert all(x.ndim == self.data[0].ndim for x in self.data), "All tensors must have the same #dims."
        assert all(x.shape == self.data[0].shape for x in self.data), "All tensors must have the same shape."
        data, dim, fn = self.data, self.channels_dim, self.reshape
        if standardize:
            data = [x.view(-1, *x.shape[dim:]) for x in self.data]
            dim = 1
            if reshape:
                data = [fn(x) for x in data]
                dim = -1
                fn = ReshapeFn()
        dim = dim % data[0].ndim
        orig_total = data[0].shape[0] * len(data)
        if max_batch_size > 0:
            total_rows = sum(x.shape[0] for x in data)
            if samplewise and self.num_samples > 0 and total_rows > self.num_samples:
                assert total_rows % self.num_samples == 0, "Cannot infer rows per calibration sample."
                rows_per_sample = total_rows // self.num_samples
                assert all(x.shape[0] % rows_per_sample == 0 for x in data)
                max_rows = max_batch_size * rows_per_sample
                data = [
                    x[i * max_rows : min((i + 1) * max_rows, x.shape[0])]
                    for x in data
                    for i in range(math.ceil(x.shape[0] / max_rows))
                ]
                if max_size > 0 and sum(x.shape[0] for x in data) > max_size * rows_per_sample:
                    max_chunks = max_size // max_batch_size
                    assert max_chunks > 0
                    data = data[:: max(1, int(len(data) // max_chunks))]
            elif data[0].shape[0] > max_batch_size:
                data = [
                    x[i * max_batch_size : (i + 1) * max_batch_size]
                    for x in data
                    for i in range(int(x.shape[0] // max_batch_size))
                ]
            if not samplewise:
                batch_size = data[0].shape[0]
                if max_size > 0 and batch_size * len(data) > max_size:
                    assert max_size >= batch_size, "max_size must be greater than or equal to batch_size."
                    data = data[:: int(len(data) // (max_size // batch_size))]
        else:
            assert max_size < 0, "max_size must be negative if max_batch_size is negative."
        used_total = data[0].shape[0] * len(data)
        ratio = used_total / orig_total
        return TensorCache(
            data,
            channels_dim=dim,
            reshape=fn,
            orig_device=self.orig_device,
            num_cached=int(math.ceil(ratio * self.num_cached)),
            num_total=int(math.ceil(ratio * self.num_total)),
            num_samples=int(math.ceil(ratio * self.num_samples)),
        )


class TensorsCache:
    """Tensors cache."""

    tensors: OrderedDict[str | int, TensorCache]
    aliases: dict[str | int, str | int]
    """Streams that were the same tensor when they were captured, each naming the one it shared.

    A module can be handed one tensor under two names -- self-attention is the case that matters,
    where the query stream and the key/value stream are one object -- and a module can care that
    they are the same object rather than merely equal. Caching each stream separately and handing
    back two tensors is enough to break that, so which streams were shared is recorded here and
    restored when they are extracted.
    """

    def __init__(
        self,
        tensors: OrderedDict[str | int, TensorCache] | TensorCache,
        aliases: dict[str | int, str | int] | None = None,
    ) -> None:
        """Post initialization."""
        self.tensors = OrderedDict({0: tensors}) if isinstance(tensors, TensorCache) else tensors
        self.aliases = dict(aliases or {})

    @property
    def num_tensors(self) -> int:
        """Get the number of tensor caches."""
        return len(self.tensors)

    def front(self) -> TensorCache:
        """Get the first tensor cache."""
        return next(iter(self.tensors.values()))

    def items(self) -> tp.ItemsView[str | int, TensorCache]:
        """Iterate over tensor caches."""
        return self.tensors.items()

    def keys(self) -> tp.KeysView[str | int]:
        """Get tensor cache keys."""
        return self.tensors.keys()

    def values(self) -> tp.ValuesView[TensorCache]:
        """Get tensor caches."""
        return self.tensors.values()

    def __getitem__(self, key: str | int) -> TensorCache:
        """Get tensor cache."""
        return self.tensors[key]

    def __iter__(self) -> tp.Iterator[TensorCache]:
        """Iterate over tensor caches."""
        return iter(self.tensors.values())

    def __len__(self) -> int:
        """Get the number of tensor caches."""
        return len(self.tensors)

    def clear(self):
        """Clear cached tensors."""
        for tensor in self.tensors.values():
            tensor.clear()

    def set_num_samples(self, num_samples: int):
        """Set the number of samples."""
        for tensor in self.tensors.values():
            tensor.num_samples = num_samples

    def derive(self, tensors: "OrderedDict[str | int, TensorCache] | dict[str | int, TensorCache]") -> "TensorsCache":
        """A new cache over reworked streams, keeping which of them were one tensor.

        Reshaping, repartitioning and reordering all rebuild the cache around new ``TensorCache``
        objects. Constructing one directly loses the aliases, and losing them is silent -- the
        streams still hold the right numbers, so nothing notices until a module that checks
        identity rather than equality refuses the call, several stages downstream and with no
        indication of where the record was dropped. Deriving keeps them.
        """
        return TensorsCache(OrderedDict(tensors), aliases=self.aliases)

    def extract(self, index: int, kwargs: dict[str, tp.Any]) -> ModuleForwardInput:
        """Extract data for binding to module forward.

        Args:
            index (`int`):
                Index.
            kwargs (`dict[str, tp.Any]`):
                Keyword arguments.

        Returns:
            `ModuleForwardInput`:
                Module forward input.
        """
        _args, _kwargs = [], {}
        _kwargs.update(kwargs)
        extracted: dict[str | int, tp.Any] = {}

        def interchangeable(key: str | int, source: str | int) -> bool:
            """Whether reading the source instead of the stream itself yields the same tensor.

            The record says the two were one object when they were captured. Everything between
            then and here -- repartitioning, reshaping, moving -- is applied per stream, so the
            substitution is only sound while the two are still being carried the same way. They
            always are; the check is here so that a future divergence degrades into two separate
            tensors, which is merely the old behaviour, rather than into the wrong tensor under
            the right name, which nothing would catch.
            """
            mine, theirs = self.tensors[key], self.tensors[source]
            return (
                len(mine.data) == len(theirs.data)
                and mine.orig_device == theirs.orig_device
                and mine.channels_dim == theirs.channels_dim
            )

        def value_of(key: str | int) -> tp.Any:
            # An aliased stream resolves to the stream it shared, so the module is handed the same
            # object it was handed when this was recorded -- not a second tensor holding the same
            # numbers. A module that checks identity rather than equality can tell the difference,
            # and at least one does.
            source = self.aliases.get(key, key)
            if source != key and not interchangeable(key, source):
                source = key
            if source not in extracted:
                tensor = self.tensors[source]
                extracted[source] = (
                    None if len(tensor.data) == 0 else tensor.data[index].to(tensor.orig_device, non_blocking=True)
                )
            return extracted[source]

        for key in self.tensors:
            value = value_of(key)
            if isinstance(key, int):
                assert len(_args) == key, f"Expected {key} args, but got {len(_args)}"
                _args.append(value)
            else:
                _kwargs[key] = value
        return ModuleForwardInput(args=_args, kwargs=_kwargs)


class IOTensorsCache:
    """Input and output cache."""

    inputs: TensorsCache | None
    outputs: TensorsCache | None

    def __init__(
        self, inputs: TensorCache | TensorsCache | None = None, outputs: TensorCache | TensorsCache | None = None
    ):
        self.inputs = TensorsCache(inputs) if isinstance(inputs, TensorCache) else inputs
        self.outputs = TensorsCache(outputs) if isinstance(outputs, TensorCache) else outputs

    def clear(self):
        """Clear cached tensors."""
        if self.inputs is not None:
            self.inputs.clear()
        if self.outputs is not None:
            self.outputs.clear()

    def set_num_samples(self, num_samples: int):
        """Set the number of samples."""
        if self.inputs is not None:
            self.inputs.set_num_samples(num_samples)
        if self.outputs is not None:
            self.outputs.set_num_samples(num_samples)
