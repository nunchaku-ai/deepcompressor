# -*- coding: utf-8 -*-
"""File-backed activation cache helpers for distributed diffusion PTQ."""

import os
import shutil
import tempfile
import typing as tp
from collections import OrderedDict

import torch

from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache


def _tensor_to_shard(
    cache: TensorCache,
    dirpath: str,
    prefix: str,
    memo: dict[int, dict[str, tp.Any]],
) -> dict[str, tp.Any]:
    if id(cache) in memo:
        return memo[id(cache)]
    paths = []
    for idx, tensor in enumerate(cache.data):
        path = os.path.join(dirpath, f"{prefix}.{idx}.pt")
        torch.save(tensor.detach().cpu(), path)
        paths.append(path)
    result = {
        "channels_dim": cache.channels_dim,
        "reshape": cache.reshape,
        "orig_device": str(cache.orig_device),
        "num_cached": cache.num_cached,
        "num_total": cache.num_total,
        "num_samples": cache.num_samples,
        "tensor_paths": paths,
    }
    memo[id(cache)] = result
    return result


def _tensors_to_shard(cache, dirpath, prefix, memo):
    if cache is None:
        return None
    return {
        "items": [
            (key, _tensor_to_shard(tensor, dirpath, f"{prefix}.{idx}", memo))
            for idx, (key, tensor) in enumerate(cache.items())
        ]
    }


def layer_cache_to_file_shard(layer_cache, *, dirpath: str, rank: int):
    os.makedirs(dirpath, exist_ok=True)
    memo = {}
    return {
        name: {
            "inputs": _tensors_to_shard(cache.inputs, dirpath, f"rank{rank}.{idx}.inputs", memo),
            "outputs": _tensors_to_shard(cache.outputs, dirpath, f"rank{rank}.{idx}.outputs", memo),
        }
        for idx, (name, cache) in enumerate(layer_cache.items())
    }


def _tensor_from_shards(shards, device, memo):
    key = tuple(tuple(shard["tensor_paths"]) for shard in shards)
    if key in memo:
        return memo[key]
    base = shards[0]
    cache = TensorCache(
        data=[
            torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            for shard in shards
            for path in shard["tensor_paths"]
        ],
        channels_dim=base["channels_dim"],
        reshape=base["reshape"],
        orig_device=device,
        num_cached=sum(shard["num_cached"] for shard in shards),
        num_total=sum(shard["num_total"] for shard in shards),
        num_samples=sum(shard["num_samples"] for shard in shards),
    )
    memo[key] = cache
    return cache


def _tensors_from_shards(shards, device, memo):
    shards = [shard for shard in shards if shard is not None]
    if not shards:
        return None
    items = OrderedDict()
    for idx, (key, _) in enumerate(shards[0]["items"]):
        items[key] = _tensor_from_shards([shard["items"][idx][1] for shard in shards], device, memo)
    return TensorsCache(items)


def layer_cache_from_file_shards(shards, device):
    memo = {}
    return {
        key: IOTensorsCache(
            inputs=_tensors_from_shards([shard[key]["inputs"] for shard in shards], device, memo),
            outputs=_tensors_from_shards([shard[key]["outputs"] for shard in shards], device, memo),
        )
        for key in shards[0]
    }


def clear_layer_cache(layer_cache) -> None:
    seen = set()
    for cache in layer_cache.values():
        if id(cache) not in seen:
            seen.add(id(cache))
            cache.clear()


def make_file_cache_dir(dist, *, env_var: str, prefix: str) -> str:
    if dist.is_main_process:
        root = os.environ.get(env_var)
        if root:
            os.makedirs(root, exist_ok=True)
        path = tempfile.mkdtemp(prefix=prefix, dir=root)
    else:
        path = None
    return dist.broadcast_object(path)


def remove_file_cache_dir(path: str | None) -> None:
    if path:
        shutil.rmtree(path, ignore_errors=True)
