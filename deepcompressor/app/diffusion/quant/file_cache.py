# -*- coding: utf-8 -*-
"""File-backed activation cache helpers for diffusion PTQ."""

import os
import shutil
import tempfile
import typing as tp
from collections import OrderedDict

import torch

from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache

__all__ = [
    "clear_layer_cache",
    "layer_cache_from_file_shards",
    "layer_cache_to_file_shard",
    "make_file_cache_dir",
    "remove_file_cache_dir",
]


def _tensor_cache_to_file_shard(
    cache: TensorCache,
    *,
    dirpath: str,
    prefix: str,
    memo: dict[int, dict[str, tp.Any]],
) -> dict[str, tp.Any]:
    cache_id = id(cache)
    if cache_id in memo:
        return memo[cache_id]
    tensor_paths: list[str] = []
    for idx, tensor in enumerate(cache.data):
        path = os.path.join(dirpath, f"{prefix}.{idx}.pt")
        torch.save(tensor.detach().cpu(), path)
        tensor_paths.append(path)
    meta = {
        "channels_dim": cache.channels_dim,
        "reshape": cache.reshape,
        "orig_device": str(cache.orig_device),
        "num_cached": cache.num_cached,
        "num_total": cache.num_total,
        "num_samples": cache.num_samples,
        "tensor_paths": tensor_paths,
    }
    memo[cache_id] = meta
    return meta


def _tensors_cache_to_file_shard(
    cache: TensorsCache | None,
    *,
    dirpath: str,
    prefix: str,
    memo: dict[int, dict[str, tp.Any]],
) -> dict[str, tp.Any] | None:
    if cache is None:
        return None
    return {
        # Which streams were one tensor is part of the cache, not an incidental detail of the
        # objects holding it. A shard that leaves it behind reconstructs a cache that still has
        # the right numbers and can no longer be replayed to a module that checks identity.
        "aliases": dict(cache.aliases),
        "items": [
            (
                key,
                _tensor_cache_to_file_shard(tensor, dirpath=dirpath, prefix=f"{prefix}.{idx}", memo=memo),
            )
            for idx, (key, tensor) in enumerate(cache.items())
        ]
    }


def layer_cache_to_file_shard(
    layer_cache: dict[str, IOTensorsCache],
    *,
    dirpath: str,
    rank: int,
) -> dict[str, tp.Any]:
    os.makedirs(dirpath, exist_ok=True)
    memo: dict[int, dict[str, tp.Any]] = {}
    return {
        module_name: {
            "inputs": _tensors_cache_to_file_shard(
                cache.inputs, dirpath=dirpath, prefix=f"rank{rank}.{module_idx}.inputs", memo=memo
            ),
            "outputs": _tensors_cache_to_file_shard(
                cache.outputs, dirpath=dirpath, prefix=f"rank{rank}.{module_idx}.outputs", memo=memo
            ),
        }
        for module_idx, (module_name, cache) in enumerate(layer_cache.items())
    }


def _load_file_tensor(path: str) -> torch.Tensor:
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def _tensor_cache_from_file_shards(
    shards: list[dict[str, tp.Any]],
    device: torch.device | str,
    memo: dict[tuple[tuple[str, ...], ...], TensorCache],
) -> TensorCache:
    cache_key = tuple(tuple(shard["tensor_paths"]) for shard in shards)
    if cache_key in memo:
        return memo[cache_key]
    base = shards[0]
    cache = TensorCache(
        data=[_load_file_tensor(path) for shard in shards for path in shard["tensor_paths"]],
        channels_dim=base["channels_dim"],
        reshape=base["reshape"],
        orig_device=device,
        num_cached=sum(shard["num_cached"] for shard in shards),
        num_total=sum(shard["num_total"] for shard in shards),
        num_samples=sum(shard["num_samples"] for shard in shards),
    )
    memo[cache_key] = cache
    return cache


def _tensors_cache_from_file_shards(
    shards: list[dict[str, tp.Any] | None],
    device: torch.device | str,
    memo: dict[tuple[tuple[str, ...], ...], TensorCache],
) -> TensorsCache | None:
    shards = [shard for shard in shards if shard is not None]
    if not shards:
        return None
    items: OrderedDict[str | int, TensorCache] = OrderedDict()
    for idx, (key, _) in enumerate(shards[0]["items"]):
        items[key] = _tensor_cache_from_file_shards(
            [shard["items"][idx][1] for shard in shards], device=device, memo=memo
        )
    # Shards written before this carried no aliases; an absent record is not a claim that the
    # streams were distinct, so it reads back as "nothing known" rather than as a contradiction.
    return TensorsCache(items, aliases=shards[0].get("aliases") or {})


def _io_cache_from_file_shards(
    shards: list[dict[str, tp.Any]],
    device: torch.device | str,
    memo: dict[tuple[tuple[str, ...], ...], TensorCache],
) -> IOTensorsCache:
    return IOTensorsCache(
        inputs=_tensors_cache_from_file_shards([shard["inputs"] for shard in shards], device=device, memo=memo),
        outputs=_tensors_cache_from_file_shards([shard["outputs"] for shard in shards], device=device, memo=memo),
    )


def layer_cache_from_file_shards(
    shards: list[dict[str, tp.Any]],
    device: torch.device | str,
) -> dict[str, IOTensorsCache]:
    keys = list(shards[0].keys())
    memo: dict[tuple[tuple[str, ...], ...], TensorCache] = {}
    return {key: _io_cache_from_file_shards([shard[key] for shard in shards], device=device, memo=memo) for key in keys}


def clear_layer_cache(layer_cache: dict[str, IOTensorsCache]) -> None:
    seen: set[int] = set()
    for cache in layer_cache.values():
        cache_id = id(cache)
        if cache_id in seen:
            continue
        seen.add(cache_id)
        cache.clear()


def make_file_cache_dir(dist, *, env_var: str, prefix: str) -> str:
    if dist.is_main_process:
        root = os.environ.get(env_var) or os.environ.get("DEEPCOMPRESSOR_FILE_CACHE_ROOT")
        root = os.path.abspath(os.path.expanduser(root or ".tmp"))
        os.makedirs(root, exist_ok=True)
        path = tempfile.mkdtemp(prefix=prefix, dir=root)
    else:
        path = None
    return dist.broadcast_object(path)


def remove_file_cache_dir(path: str | None) -> None:
    if path:
        shutil.rmtree(path, ignore_errors=True)
