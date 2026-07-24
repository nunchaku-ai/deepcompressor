# -*- coding: utf-8 -*-
"""Helpers for torchrun-style distributed jobs."""

import os
from dataclasses import dataclass
from datetime import timedelta

import torch

__all__ = ["DistributedRuntime", "get_distributed_runtime"]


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

    def barrier(self) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def broadcast_object(self, obj):
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return obj
        values = [obj]
        torch.distributed.broadcast_object_list(values, src=0)
        return values[0]

    def all_gather_object(self, obj) -> list:
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return [obj]
        values = [None for _ in range(self.world_size)]
        torch.distributed.all_gather_object(values, obj)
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
