# -*- coding: utf-8 -*-

import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from deepcompressor.app.diffusion.dist import (
    DistributedPtqContext,
    atomic_torch_save,
    dataset_fingerprint,
    execute_task_shards,
    greedy_task_assignments,
)
from deepcompressor.app.diffusion.quant.file_cache import make_file_cache_dir, remove_file_cache_dir
from deepcompressor.utils.distributed import (
    DistributedRuntime,
    copy_collective_payload_to_cpu,
    validate_collective_payload,
)


def _run_distributed_consistency_worker(rank: int, world_size: int, rendezvous: str, output_dir: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        runtime = DistributedRuntime(rank=rank, local_rank=rank, world_size=world_size)
        context = DistributedPtqContext(runtime=runtime, sample_sharding=True, low_rank_task_parallel=True)
        context.assert_same_dataset([{"sample": 0}, {"sample": 1}])
        results = execute_task_shards(
            list(range(7)),
            lambda task: torch.tensor([task * task], dtype=torch.float32),
            key=lambda task: str(task),
            cost=lambda task: task + 1,
            runtime=runtime,
            file_cache_dir=output_dir,
        )
        atomic_torch_save(results, Path(output_dir) / f"result-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


class DiffusionDistributedSafetyTest(unittest.TestCase):
    def test_object_collectives_are_routed_through_safe_runtime(self) -> None:
        root = Path(__file__).resolve().parents[1] / "deepcompressor"
        violations = []
        for path in root.rglob("*.py"):
            if path.as_posix().endswith("deepcompressor/utils/distributed.py"):
                continue
            tree = ast.parse(path.read_text(), filename=path.as_posix())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr == "all_gather_object" and isinstance(node.func.value, ast.Attribute):
                    if node.func.value.attr == "distributed":
                        violations.append(f"{path.relative_to(root)}:{node.lineno}")
        self.assertEqual(violations, [])

    def test_collective_payload_is_cpu_detached_contiguous_copy(self) -> None:
        source = torch.arange(12.0, requires_grad=True).view(3, 4).t()
        payload = copy_collective_payload_to_cpu({"tensor": source})
        copied = payload["tensor"]

        validate_collective_payload(payload)
        self.assertEqual(copied.device.type, "cpu")
        self.assertFalse(copied.requires_grad)
        self.assertTrue(copied.is_contiguous())
        self.assertNotEqual(copied.data_ptr(), source.data_ptr())

    def test_validate_collective_payload_rejects_attached_tensor(self) -> None:
        with self.assertRaisesRegex(ValueError, "detached"):
            validate_collective_payload(torch.ones(1, requires_grad=True))

    def test_atomic_torch_save_replaces_destination(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            path = Path(dirpath) / "cache.pt"
            atomic_torch_save({"version": torch.tensor(1)}, path)
            atomic_torch_save({"version": torch.tensor(2)}, path)

            loaded = torch.load(path, weights_only=True)
            self.assertEqual(loaded["version"].item(), 2)
            self.assertEqual([entry.name for entry in Path(dirpath).iterdir()], ["cache.pt"])

    def test_file_cache_honors_configured_root(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {"TEST_DIFFUSION_CACHE_ROOT": root}):
                path = make_file_cache_dir(
                    DistributedRuntime(), env_var="TEST_DIFFUSION_CACHE_ROOT", prefix="test-"
                )
            self.assertEqual(Path(path).parent, Path(root))
            remove_file_cache_dir(path)

    def test_rank_zero_decision_has_single_rank_fallback(self) -> None:
        context = DistributedPtqContext(runtime=DistributedRuntime())
        self.assertEqual(context.rank_zero_decide(lambda: "load"), "load")

    def test_context_always_initializes_torchrun_process_group(self) -> None:
        runtime = DistributedRuntime()
        with mock.patch("deepcompressor.app.diffusion.dist.get_distributed_runtime", return_value=runtime) as create:
            context = DistributedPtqContext.create()

        create.assert_called_once_with(initialize=True)
        self.assertIs(context.runtime, runtime)

    def test_multi_rank_collectives_fail_if_process_group_is_missing(self) -> None:
        runtime = DistributedRuntime(rank=1, local_rank=1, world_size=2)
        with mock.patch("torch.distributed.is_initialized", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "process group is not initialized"):
                runtime.broadcast_object(None)
            with self.assertRaisesRegex(RuntimeError, "process group is not initialized"):
                runtime.all_gather_object("fingerprint")
            with self.assertRaisesRegex(RuntimeError, "process group is not initialized"):
                runtime.barrier()


class DiffusionTaskShardingTest(unittest.TestCase):
    def test_greedy_assignment_balances_unequal_tasks(self) -> None:
        assignments = greedy_task_assignments([10, 9, 8, 1, 1, 1], world_size=3)

        self.assertEqual(sorted(index for assignment in assignments for index in assignment.indexes), list(range(6)))
        self.assertEqual([assignment.cost for assignment in assignments], [10, 10, 10])

    def test_generic_executor_uses_same_path_in_single_rank_mode(self) -> None:
        tasks = [("large", 5), ("small", 1)]
        results = execute_task_shards(
            tasks,
            lambda task: torch.full((task[1],), float(task[1]), requires_grad=True),
            key=lambda task: task[0],
            cost=lambda task: task[1],
            runtime=DistributedRuntime(),
        )

        self.assertEqual(set(results), {"large", "small"})
        validate_collective_payload(results)

    def test_generic_executor_supports_file_backed_gather(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            results = execute_task_shards(
                [("task", 3)],
                lambda task: torch.arange(task[1], dtype=torch.float32),
                key=lambda task: task[0],
                cost=lambda task: task[1],
                runtime=DistributedRuntime(),
                file_cache_dir=dirpath,
            )

            self.assertTrue(torch.equal(results["task"], torch.arange(3, dtype=torch.float32)))

    def test_dataset_fingerprint_is_stable_and_sensitive(self) -> None:
        first = dataset_fingerprint([{"prompt": "a"}, {"prompt": "b"}])
        second = dataset_fingerprint([{"prompt": "a"}, {"prompt": "b"}])
        changed = dataset_fingerprint([{"prompt": "a"}, {"prompt": "c"}])

        self.assertEqual(first, second)
        self.assertNotEqual(first, changed)

    def test_two_rank_gloo_results_match_single_rank(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            rendezvous = (Path(dirpath) / "rendezvous").as_posix()
            torch.multiprocessing.start_processes(
                _run_distributed_consistency_worker,
                args=(2, rendezvous, dirpath),
                nprocs=2,
                join=True,
                start_method="spawn",
            )
            rank_results = [torch.load(Path(dirpath) / f"result-{rank}.pt", weights_only=True) for rank in range(2)]

            self.assertEqual(set(rank_results[0]), {str(index) for index in range(7)})
            for key in rank_results[0]:
                self.assertTrue(torch.equal(rank_results[0][key], rank_results[1][key]))


if __name__ == "__main__":
    unittest.main()
