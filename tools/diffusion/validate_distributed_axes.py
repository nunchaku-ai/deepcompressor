# -*- coding: utf-8 -*-
"""Validate diffusion PTQ distributed axes under torchrun."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import torch

from deepcompressor.app.diffusion.dist import (
    DistributedPtqContext,
    execute_task_shards,
)


def _tensor_digest(values: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(values.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _assert_results(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    if actual.keys() != expected.keys():
        raise AssertionError(f"result keys differ: {actual.keys()} != {expected.keys()}")
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Rank-zero JSON evidence path")
    parser.add_argument("--work-dir", required=True, help="Shared file-backed gather directory")
    args = parser.parse_args()

    env_rank = int(os.environ.get("RANK", "0"))

    def stage(name: str) -> None:
        print(f"[rank {env_rank}] {name}", flush=True)

    started = time.perf_counter()
    stage("initializing process group")
    context = DistributedPtqContext.create(
        sample_sharding=True,
        smooth_task_parallel=True,
        low_rank_task_parallel=True,
    )
    runtime = context.runtime
    device = runtime.device
    stage(f"initialized {torch.distributed.get_backend()} on {device}")
    torch.cuda.reset_peak_memory_stats(device)

    dataset = [{"sample": index, "value": index * 3} for index in range(23)]
    stage("validating dataset fingerprint")
    fingerprint = context.assert_same_dataset(dataset)
    local_samples = tuple(range(runtime.rank, len(dataset), runtime.world_size))
    sample_shards = runtime.all_gather_object(local_samples)
    flattened_samples = sorted(index for shard in sample_shards for index in shard)
    if flattened_samples != list(range(len(dataset))):
        raise AssertionError(f"sample shards do not cover the dataset exactly once: {sample_shards}")
    stage("validated sample sharding")

    smooth_tasks = tuple(range(13))
    smooth_reference = {
        str(index): torch.tensor([index + 0.25, index * index + 0.5], dtype=torch.float32)
        for index in smooth_tasks
    }
    smooth_results = execute_task_shards(
        smooth_tasks,
        lambda index: torch.tensor(
            [index + 0.25, index * index + 0.5], device=device, dtype=torch.float32
        ),
        key=str,
        cost=lambda index: (index % 5) + 1,
        runtime=runtime,
    )
    _assert_results(smooth_results, smooth_reference)
    stage("validated smooth task gather")

    work_dir = Path(args.work_dir)
    if context.is_main_process:
        work_dir.mkdir(parents=True, exist_ok=True)
    context.barrier()
    branch_tasks = tuple(range(11))
    branch_reference = {
        str(index): torch.arange(8, dtype=torch.float32).reshape(2, 4) * (index + 1)
        for index in branch_tasks
    }
    branch_results = execute_task_shards(
        branch_tasks,
        lambda index: torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4) * (index + 1),
        key=str,
        cost=lambda index: 11 - index,
        runtime=runtime,
        file_cache_dir=work_dir,
    )
    _assert_results(branch_results, branch_reference)
    stage("validated file-backed branch gather")

    local_evidence = {
        "rank": runtime.rank,
        "local_rank": runtime.local_rank,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
        "sample_indexes": local_samples,
        "smooth_digest": _tensor_digest(smooth_results),
        "branch_digest": _tensor_digest(branch_results),
    }
    ranks = runtime.all_gather_object(local_evidence)
    if len({rank["smooth_digest"] for rank in ranks}) != 1:
        raise AssertionError("smooth results differ across ranks")
    if len({rank["branch_digest"] for rank in ranks}) != 1:
        raise AssertionError("low-rank branch results differ across ranks")
    stage("validated cross-rank digests")

    if context.is_main_process:
        payload = {
            "backend": torch.distributed.get_backend(),
            "world_size": runtime.world_size,
            "dataset_fingerprint": fingerprint,
            "sample_count": len(dataset),
            "smooth_task_count": len(smooth_tasks),
            "branch_task_count": len(branch_tasks),
            "ranks": ranks,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, sort_keys=True)
                file.write("\n")
            os.replace(temporary_path, output)
        except BaseException:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise
        print(json.dumps(payload, sort_keys=True), flush=True)
    context.barrier()
    if context.is_main_process:
        for path in work_dir.glob("task-results-rank-*.pt"):
            path.unlink()
        work_dir.rmdir()
    context.barrier()
    torch.distributed.destroy_process_group()
    stage("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
