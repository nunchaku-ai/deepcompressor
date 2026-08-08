# -*- coding: utf-8 -*-
"""Helpers for torchrun-style distributed jobs."""

import os
import typing as tp
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import timedelta

import torch

__all__ = [
    "DistributedRuntime",
    "copy_collective_payload_to_cpu",
    "get_distributed_runtime",
    "validate_collective_payload",
]

_TENSOR_DEVICE_BY_BACKEND = {"nccl": "cuda"}

_OBJECT_COLLECTIVE_GROUP = None
_OBJECT_COLLECTIVE_WORLD = None


def _get_object_collective_group():
    """Use Gloo for CPU object collectives when the default group is NCCL."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return None
    if str(torch.distributed.get_backend()).lower() != "nccl":
        return None
    global _OBJECT_COLLECTIVE_GROUP, _OBJECT_COLLECTIVE_WORLD
    world = torch.distributed.group.WORLD
    if _OBJECT_COLLECTIVE_GROUP is None or _OBJECT_COLLECTIVE_WORLD is not world:
        _OBJECT_COLLECTIVE_GROUP = torch.distributed.new_group(backend="gloo")
        _OBJECT_COLLECTIVE_WORLD = world
    return _OBJECT_COLLECTIVE_GROUP


def _get_tensor_collective_group(tensor: torch.Tensor):
    """Route a tensor collective away from the default group when the device does not match."""
    backend = str(torch.distributed.get_backend()).lower()
    required_device = _TENSOR_DEVICE_BY_BACKEND.get(backend)
    if required_device is None or tensor.device.type == required_device:
        return None
    return _get_object_collective_group()


def copy_collective_payload_to_cpu(value: tp.Any) -> tp.Any:
    """Copy tensors in an object-collective payload to safe CPU storage."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu").contiguous().clone()
    if isinstance(value, dict):
        return type(value)((key, copy_collective_payload_to_cpu(item)) for key, item in value.items())
    if isinstance(value, list):
        return [copy_collective_payload_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        items = [copy_collective_payload_to_cpu(item) for item in value]
        if hasattr(value, "_fields"):
            return type(value)(*items)
        return type(value)(items)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{field.name: copy_collective_payload_to_cpu(getattr(value, field.name)) for field in fields(value)},
        )
    return value


def validate_collective_payload(value: tp.Any, *, path: str = "payload") -> None:
    """Reject tensors that are unsafe to serialize through object collectives."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(f"{path} must be on CPU, got {value.device}")
        if value.requires_grad or value.grad_fn is not None:
            raise ValueError(f"{path} must be detached")
        if not value.is_contiguous():
            raise ValueError(f"{path} must be contiguous")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            validate_collective_payload(item, path=f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            validate_collective_payload(item, path=f"{path}[{index}]")
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            validate_collective_payload(getattr(value, field.name), path=f"{path}.{field.name}")


@dataclass(frozen=True)
class DistributedRuntime:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device("cuda", self.local_rank) if self.is_distributed else torch.device("cuda")

    def _require_collectives(self) -> bool:
        if self.world_size == 1:
            return False
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError(
                f"distributed runtime has world_size={self.world_size}, but the process group is not initialized"
            )
        actual_world_size = torch.distributed.get_world_size()
        if actual_world_size != self.world_size:
            raise RuntimeError(
                f"distributed world-size mismatch: runtime={self.world_size}, process_group={actual_world_size}"
            )
        return True

    def barrier(self) -> None:
        if self._require_collectives():
            torch.distributed.barrier(group=_get_object_collective_group())

    def broadcast_object(self, obj):
        if not self._require_collectives():
            return obj
        values = [obj]
        torch.distributed.broadcast_object_list(values, src=0, group=_get_object_collective_group())
        return values[0]

    def broadcast_tensor_(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        """Broadcast a tensor in place from ``src`` onto every rank.

        Unlike the object collectives this keeps device tensors on the device, so it is the
        cheap way to republish a result that every rank must hold identically.
        """
        if not self._require_collectives():
            return tensor
        if not tensor.is_contiguous():
            raise ValueError("broadcast payload must be contiguous")
        torch.distributed.broadcast(tensor, src=src, group=_get_tensor_collective_group(tensor))
        return tensor

    def sum_tensor_(self, tensor: torch.Tensor) -> torch.Tensor:
        """Add a tensor up across every rank, returning the total to all of them.

        This is how a quantity every rank computed a part of becomes the whole on all of
        them at once, which an object collective cannot do without a round trip to host
        memory. The result replaces the input, so a caller that has to keep its own share
        should pass a copy.
        """
        if not self._require_collectives():
            return tensor
        if not tensor.is_contiguous():
            raise ValueError("all-reduce payload must be contiguous")
        torch.distributed.all_reduce(
            tensor, op=torch.distributed.ReduceOp.SUM, group=_get_tensor_collective_group(tensor)
        )
        return tensor

    def all_gather_object(self, obj) -> list:
        obj = copy_collective_payload_to_cpu(obj)
        validate_collective_payload(obj)
        if not self._require_collectives():
            return [obj]
        values = [None for _ in range(self.world_size)]
        torch.distributed.all_gather_object(values, obj, group=_get_object_collective_group())
        return values


def get_distributed_runtime(*, initialize: bool = True) -> DistributedRuntime:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if initialize and world_size > 1:
        if not torch.distributed.is_available():
            raise RuntimeError("torch.distributed is not available but WORLD_SIZE > 1")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        if not torch.distributed.is_initialized():
            backend = os.environ.get("DEEPCOMPRESSOR_DISTRIBUTED_BACKEND")
            backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
            timeout = int(os.environ.get("DEEPCOMPRESSOR_DISTRIBUTED_TIMEOUT_SECONDS", "21600"))
            torch.distributed.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=timedelta(seconds=timeout),
            )
    return DistributedRuntime(rank=rank, local_rank=local_rank, world_size=world_size)
