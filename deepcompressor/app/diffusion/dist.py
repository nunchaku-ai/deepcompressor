# -*- coding: utf-8 -*-
"""Distributed orchestration and safety helpers for diffusion PTQ."""

import hashlib
import json
import os
import tempfile
import typing as tp
from dataclasses import dataclass
from pathlib import Path

import torch

from deepcompressor.utils.distributed import (
    DistributedRuntime,
    copy_collective_payload_to_cpu,
    get_distributed_runtime,
)

__all__ = [
    "DistributedPtqContext",
    "TaskAssignment",
    "assert_same_dataset_fingerprint",
    "atomic_torch_save",
    "dataset_fingerprint",
    "execute_task_shards",
    "greedy_task_assignments",
]

_TaskT = tp.TypeVar("_TaskT")


def atomic_torch_save(value: tp.Any, path: str | os.PathLike[str]) -> None:
    """Publish a torch checkpoint atomically from a temporary sibling file."""
    path = os.fspath(path)
    dirpath = os.path.dirname(os.path.abspath(path))
    os.makedirs(dirpath, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=dirpath)
    os.close(fd)
    try:
        torch.save(value, temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def _fingerprint_value(value: tp.Any) -> tp.Any:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device="cpu").contiguous()
        digest = hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
        return {"tensor": {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": digest}}
    if isinstance(value, dict):
        return {
            str(key): _fingerprint_value(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]
    if isinstance(value, Path):
        return os.fspath(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def dataset_fingerprint(dataset: tp.Any) -> str:
    """Return a stable identity for dataset sharding checks."""
    native = getattr(dataset, "_fingerprint", None)
    filepaths = getattr(dataset, "filepaths", None)
    if native:
        payload = {"native": str(native), "length": len(dataset)}
    elif filepaths is not None:
        payload = {
            "length": len(dataset),
            "files": [
                {"path": os.path.abspath(os.fspath(path)), "size": os.path.getsize(path)}
                for path in filepaths
            ],
        }
    else:
        payload = {"length": len(dataset), "data": _fingerprint_value(dataset)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_same_dataset_fingerprint(dataset: tp.Any, runtime: DistributedRuntime) -> str:
    """Verify every rank sees the same dataset before applying rank-local sharding."""
    fingerprint = dataset_fingerprint(dataset)
    fingerprints = runtime.all_gather_object(fingerprint)
    if len(set(fingerprints)) != 1:
        details = ", ".join(f"rank {rank}: {value}" for rank, value in enumerate(fingerprints))
        raise RuntimeError(f"Dataset fingerprints differ across ranks: {details}")
    return fingerprint


@dataclass(frozen=True)
class TaskAssignment:
    rank: int
    indexes: tuple[int, ...]
    cost: float


def greedy_task_assignments(costs: tp.Sequence[int | float], world_size: int) -> tuple[TaskAssignment, ...]:
    """Assign expensive tasks first to the currently least-loaded rank."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    normalized = [float(cost) for cost in costs]
    if any(cost < 0 for cost in normalized):
        raise ValueError("task costs must be non-negative")
    indexes_by_rank: list[list[int]] = [[] for _ in range(world_size)]
    loads = [0.0] * world_size
    for index in sorted(range(len(normalized)), key=lambda idx: (-normalized[idx], idx)):
        rank = min(range(world_size), key=lambda candidate: (loads[candidate], candidate))
        indexes_by_rank[rank].append(index)
        loads[rank] += normalized[index]
    return tuple(
        TaskAssignment(rank=rank, indexes=tuple(sorted(indexes)), cost=loads[rank])
        for rank, indexes in enumerate(indexes_by_rank)
    )


def execute_task_shards(
    tasks: tp.Sequence[_TaskT],
    worker: tp.Callable[[_TaskT], tp.Any],
    *,
    key: tp.Callable[[_TaskT], str],
    cost: tp.Callable[[_TaskT], int | float],
    runtime: DistributedRuntime,
    file_cache_dir: str | os.PathLike[str] | None = None,
) -> dict[str, tp.Any]:
    """Execute rank-local tasks and gather unique CPU-safe results."""
    assignments = greedy_task_assignments([cost(task) for task in tasks], runtime.world_size)
    local_results = {key(tasks[index]): worker(tasks[index]) for index in assignments[runtime.rank].indexes}
    local_results = copy_collective_payload_to_cpu(local_results)
    if file_cache_dir is not None:
        shard_path = os.path.join(os.fspath(file_cache_dir), f"task-results-rank-{runtime.rank}.pt")
        atomic_torch_save(local_results, shard_path)
        local_results.clear()
        shard_paths = runtime.all_gather_object(shard_path)
        shards = [torch.load(path, map_location="cpu", mmap=True, weights_only=True) for path in shard_paths]
    else:
        shards = runtime.all_gather_object(local_results)
    merged: dict[str, tp.Any] = {}
    for rank, shard in enumerate(shards):
        overlap = set(merged).intersection(shard)
        if overlap:
            raise RuntimeError(f"Duplicate task results from rank {rank}: {sorted(overlap)}")
        merged.update(shard)
    return merged


@dataclass
class DistributedPtqContext:
    """Single source of truth for diffusion PTQ rank behavior."""

    runtime: DistributedRuntime
    sample_sharding: bool = False
    smooth_task_parallel: bool = False
    low_rank_task_parallel: bool = False
    gptq_task_parallel: bool = False

    @classmethod
    def create(
        cls,
        *,
        sample_sharding: bool = False,
        smooth_task_parallel: bool = False,
        low_rank_task_parallel: bool = False,
        gptq_task_parallel: bool = False,
    ) -> "DistributedPtqContext":
        return cls(
            runtime=get_distributed_runtime(initialize=True),
            sample_sharding=sample_sharding,
            smooth_task_parallel=smooth_task_parallel,
            low_rank_task_parallel=low_rank_task_parallel,
            gptq_task_parallel=gptq_task_parallel,
        )

    @property
    def rank(self) -> int:
        return self.runtime.rank

    @property
    def local_rank(self) -> int:
        return self.runtime.local_rank

    @property
    def world_size(self) -> int:
        return self.runtime.world_size

    @property
    def is_distributed(self) -> bool:
        return self.runtime.is_distributed

    @property
    def is_main_process(self) -> bool:
        return self.runtime.is_main_process

    @property
    def device(self) -> torch.device:
        return self.runtime.device

    @property
    def cache_read_only(self) -> bool:
        return not self.is_main_process

    @property
    def save_outputs(self) -> bool:
        return self.is_main_process

    def barrier(self) -> None:
        self.runtime.barrier()

    def broadcast_object(self, value: tp.Any) -> tp.Any:
        return self.runtime.broadcast_object(value)

    def rank_zero_decide(self, callback: tp.Callable[[], _TaskT]) -> _TaskT:
        """Evaluate a control-flow decision once on rank 0 and broadcast it."""
        value = callback() if self.is_main_process else None
        return tp.cast(_TaskT, self.broadcast_object(value))

    def path_exists(self, path: str | os.PathLike[str] | None) -> bool:
        return self.rank_zero_decide(lambda: bool(path) and os.path.exists(os.fspath(path)))

    def synchronize_timestamp(self, timestamp: str) -> str:
        return tp.cast(str, self.broadcast_object(timestamp if self.is_main_process else None))

    def prepare_output(self, output: tp.Any) -> tuple[str, str]:
        """Lock the shared output once and return rank-local config/log paths."""
        output.timestamp = self.synchronize_timestamp(output.timestamp)
        if self.is_main_process:
            output.lock()
        self.barrier()
        if self.is_main_process:
            return output.get_running_job_path("config.yaml"), output.get_running_job_path("run.log")
        rank_dirpath = os.path.join(output.running_job_dirpath, f"rank-{self.rank}")
        os.makedirs(rank_dirpath, exist_ok=True)
        return os.path.join(rank_dirpath, "config.yaml"), os.path.join(rank_dirpath, "run.log")

    def finish_output(self, output: tp.Any, *, error: bool = False) -> None:
        self.barrier()
        if self.is_main_process:
            output.unlock(error=error)

    def local_task_indexes(self, costs: tp.Sequence[int | float]) -> tuple[int, ...]:
        return greedy_task_assignments(costs, self.world_size)[self.rank].indexes

    def assert_same_dataset(self, dataset: tp.Any) -> str:
        return assert_same_dataset_fingerprint(dataset, self.runtime)

    def publish_cache(self, value: tp.Any, path: str | os.PathLike[str]) -> None:
        """Atomically publish on rank 0, then release all readers together."""
        if self.is_main_process:
            atomic_torch_save(value, path)
        self.barrier()
