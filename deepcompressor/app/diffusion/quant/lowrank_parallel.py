# -*- coding: utf-8 -*-
"""Pure helpers for low-rank task parallelism."""

import torch

from deepcompressor.app.diffusion.dist import greedy_task_assignments

__all__ = ["copy_branch_shard_to_cpu", "get_local_task_indexes", "merge_branch_shards"]


def copy_branch_shard_to_cpu(
    shard: dict[str, dict[str, torch.Tensor]],
) -> dict[str, dict[str, torch.Tensor]]:
    """Return a detached CPU copy suitable for object-based collectives."""
    return {
        task_name: {name: value.detach().cpu().clone() for name, value in state.items()}
        for task_name, state in shard.items()
    }


def get_local_task_indexes(
    num_tasks: int,
    rank: int,
    world_size: int,
    costs: list[int | float] | tuple[int | float, ...] | None = None,
) -> list[int]:
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if costs is None:
        costs = [1] * num_tasks
    if len(costs) != num_tasks:
        raise ValueError(f"expected {num_tasks} task costs, got {len(costs)}")
    return list(greedy_task_assignments(costs, world_size)[rank].indexes)


def merge_branch_shards(shards: list[dict[str, dict[str, torch.Tensor]]]) -> dict[str, dict[str, torch.Tensor]]:
    merged: dict[str, dict[str, torch.Tensor]] = {}
    for shard in shards:
        overlap = set(merged).intersection(shard)
        if overlap:
            raise RuntimeError(f"Duplicate low-rank branch task results: {sorted(overlap)}")
        merged.update(shard)
    return merged
