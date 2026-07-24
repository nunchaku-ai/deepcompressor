# -*- coding: utf-8 -*-
"""Task-parallel helpers for smooth calibration."""

__all__ = ["get_local_smooth_candidate_ids"]


def get_local_smooth_candidate_ids(population_size: int, rank: int, world_size: int) -> list[int]:
    if population_size <= 0:
        return []
    if rank < 0 or rank >= world_size:
        raise ValueError(f"invalid rank {rank} for world_size {world_size}")
    candidate_ids = list(range(rank, population_size, world_size))
    return candidate_ids or [rank % population_size]
