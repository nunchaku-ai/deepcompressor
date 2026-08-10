# -*- coding: utf-8 -*-
"""Pure helpers for low-rank task parallelism."""

import os
import typing as tp

import torch

from deepcompressor.app.diffusion.dist import greedy_task_assignments
from deepcompressor.calib.lowrank import get_local_low_rank_sample_ids

__all__ = [
    "LowRankParallelAxis",
    "choose_low_rank_parallel_axis",
    "copy_branch_shard_to_cpu",
    "get_local_low_rank_sample_ids",
    "get_local_task_indexes",
    "low_rank_parallel_axis_override",
    "merge_branch_shards",
]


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


# region choosing the axis
#
# Low-rank branches are calibrated one projection group at a time, and the groups of a block are
# handed out across ranks. That divides well only while no single group is larger than a rank's
# fair share -- and on a single-stream block one of them is: the feed-forward's first projection
# is half the block's weight on its own, so four ranks finish in the time that one group takes
# and three of them spend most of it waiting. Adding ranks does not help; the largest group is
# the floor.
#
# The samples divide evenly whatever the groups look like. A candidate's error is a sum over
# calibration samples and nothing else -- the branch is factorised from the weights, and the error
# only picks the winner and stops the iteration -- so a rank can sum its share and have the totals
# added up. Every rank then sees the same total, picks the same branch and stops on the same
# iteration, which is what keeps them in step without comparing notes.
#
# The two cannot both be used. Dividing by group puts the ranks in different searches; dividing by
# sample requires them to be in the same one, at the same point, to add their errors together. So
# one is chosen per block, on the only question that matters: whether the groups are divisible.

LowRankParallelAxis = tp.Literal["task", "sample"]


def choose_low_rank_parallel_axis(
    *,
    task_parallel: bool,
    world_size: int,
    task_costs: tp.Sequence[float],
    num_samples: int,
    override: str | None = None,
) -> LowRankParallelAxis:
    """Pick the axis for one block's branches.

    Args:
        task_parallel (`bool`):
            Whether the configuration asked for any division at all.
        world_size (`int`):
            How many ranks are taking part.
        task_costs (`Sequence[float]`):
            What each projection group costs, in weight elements. The shape of this is the whole
            question: one that dominates the sum cannot be divided by adding ranks.
        num_samples (`int`):
            How many calibration samples the error is summed over.
        override (`str` or `None`, *optional*, defaults to `None`):
            An axis to use regardless. For getting back to the previous behaviour without editing
            a recipe, not for tuning.

    Returns:
        `LowRankParallelAxis`:
            ``task`` or ``sample``.
    """
    if override is not None:
        axis = override.strip().lower()
        if axis not in ("task", "sample"):
            raise ValueError(f"unknown low-rank parallel axis {override!r}; expected 'task' or 'sample'")
        return tp.cast(LowRankParallelAxis, axis)
    if not task_parallel or world_size <= 1:
        return "task"
    # The sample axis needs enough samples to give every rank one, and needs them all in the same
    # search -- which is only true when every rank runs every group.
    if num_samples < world_size:
        return "task"
    costs = [cost for cost in task_costs if cost > 0]
    if not costs:
        return "task"
    # What the group axis can reach: the total divided by the largest group, because that group
    # is one rank's serial work no matter how many ranks there are.
    reachable = sum(costs) / max(costs)
    return "sample" if reachable < world_size else "task"


def low_rank_parallel_axis_override() -> str | None:
    """The axis named by the environment, if one is."""
    return os.environ.get("DEEPCOMPRESSOR_LOWRANK_PARALLEL_AXIS") or None
# endregion
