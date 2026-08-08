# -*- coding: utf-8 -*-
"""Task-parallel helpers for smooth calibration.

A grid search over smoothing scales has two independent axes it can be split along, and
they do not cost the same.

Splitting the *candidates* leaves the reference outputs -- the unquantized outputs every
candidate is compared against -- to be recomputed in full on every rank. That reference is
one candidate's worth of forward passes, and it does not get cheaper as ranks are added, so
it is a fixed serial floor: with a population of 24 and a per-candidate cost of 4 seconds,
two ranks reach 1.9x but eight reach only 5.4x, and nothing reaches past about 14x.

Splitting the *samples* has no such floor. A rank computes the reference only for the
batches it will evaluate, so every part of the work divides, and the errors -- one scalar
per candidate at layer granularity -- are summed back with a collective small enough to
disappear. It also holds only its share of the reference outputs, which is what the search
keeps resident on the device.

The sample axis is therefore preferred wherever it applies, which is the outputs-error
objective with at least as many batches as ranks. The candidate axis remains for everything
else: the tensor-error objective has no samples to split, and a batch count below the world
size cannot be divided without leaving a rank with nothing to reduce.
"""

__all__ = [
    "SmoothParallelAxis",
    "choose_smooth_parallel_axis",
    "get_local_smooth_candidate_ids",
    "get_local_smooth_sample_ids",
]

SmoothParallelAxis = str
"""Which axis of the search the ranks divide: ``"none"``, ``"sample"`` or ``"candidate"``."""


def get_local_smooth_candidate_ids(population_size: int, rank: int, world_size: int) -> list[int]:
    if population_size <= 0:
        return []
    if rank < 0 or rank >= world_size:
        raise ValueError(f"invalid rank {rank} for world_size {world_size}")
    candidate_ids = list(range(rank, population_size, world_size))
    return candidate_ids or [rank % population_size]


def get_local_smooth_sample_ids(num_samples: int, rank: int, world_size: int) -> list[int]:
    """Split the cached activation batches over the ranks.

    Every rank must come back with something to contribute to the summed error, so this
    refuses a split that would leave one empty rather than silently weighting the batches
    it does hand out. ``choose_smooth_parallel_axis`` is what keeps that from happening.
    """
    if rank < 0 or rank >= world_size:
        raise ValueError(f"invalid rank {rank} for world_size {world_size}")
    if num_samples < world_size:
        raise ValueError(
            f"cannot split {num_samples} calibration batches over {world_size} ranks; "
            "the candidate axis is the fallback for this case"
        )
    return list(range(rank, num_samples, world_size))


def choose_smooth_parallel_axis(
    *,
    task_parallel: bool,
    world_size: int,
    population_size: int,
    num_samples: int,
    splits_samples: bool,
    override: str | None = None,
) -> SmoothParallelAxis:
    """Pick the axis the ranks divide the search along.

    Args:
        task_parallel (`bool`):
            Whether the configuration asked for the ranks to be used at all.
        world_size (`int`):
            The number of ranks.
        population_size (`int`):
            The number of candidates in the search.
        num_samples (`int`):
            The number of cached activation batches the error is summed over.
        splits_samples (`bool`):
            Whether the objective evaluates one batch at a time, and so has a sample axis.
        override (`str` or `None`, *optional*, defaults to `None`):
            An axis asked for by name, which is honoured only where it would work.

    Returns:
        `SmoothParallelAxis`:
            The axis to divide along.
    """
    if override is not None and override not in ("candidate", "sample"):
        raise ValueError(f"unknown smooth parallel axis {override!r}; expected 'candidate' or 'sample'")
    if not task_parallel or world_size <= 1 or population_size <= 0:
        return "none"
    if override == "candidate":
        return "candidate"
    if splits_samples and num_samples >= world_size:
        return "sample"
    return "candidate"
