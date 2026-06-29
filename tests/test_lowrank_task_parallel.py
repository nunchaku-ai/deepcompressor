# -*- coding: utf-8 -*-

import importlib.util
from pathlib import Path
import unittest

import torch

module_path = Path(__file__).resolve().parents[1] / "deepcompressor/app/diffusion/quant/lowrank_parallel.py"
module_spec = importlib.util.spec_from_file_location("diffusion_quant_lowrank", module_path)
lowrank_module = importlib.util.module_from_spec(module_spec)
assert module_spec.loader is not None
module_spec.loader.exec_module(lowrank_module)

get_local_task_indexes = lowrank_module.get_local_task_indexes
merge_branch_shards = lowrank_module.merge_branch_shards


class LowRankTaskParallelTest(unittest.TestCase):
    def test_task_assignment_covers_each_task_once(self):
        assignments = [get_local_task_indexes(num_tasks=10, rank=rank, world_size=3) for rank in range(3)]
        flattened = sorted(idx for rank_tasks in assignments for idx in rank_tasks)

        self.assertEqual(flattened, list(range(10)))
        self.assertEqual(assignments[0], [0, 3, 6, 9])
        self.assertEqual(assignments[1], [1, 4, 7])
        self.assertEqual(assignments[2], [2, 5, 8])

    def test_task_assignment_rejects_invalid_rank(self):
        with self.assertRaises(ValueError):
            get_local_task_indexes(num_tasks=2, rank=2, world_size=2)

    def test_merge_branch_shards_preserves_existing_format(self):
        shard0 = {"block.0.q": {"a.weight": torch.ones(1)}}
        shard1 = {"block.0.k": {"a.weight": torch.zeros(1)}}

        merged = merge_branch_shards([shard0, shard1])

        self.assertEqual(set(merged), {"block.0.q", "block.0.k"})
        self.assertTrue(torch.equal(merged["block.0.q"]["a.weight"], torch.ones(1)))
        self.assertTrue(torch.equal(merged["block.0.k"]["a.weight"], torch.zeros(1)))

    def test_merge_branch_shards_rejects_duplicates(self):
        shard0 = {"block.0.q": {"a.weight": torch.ones(1)}}
        shard1 = {"block.0.q": {"a.weight": torch.zeros(1)}}

        with self.assertRaises(RuntimeError):
            merge_branch_shards([shard0, shard1])


if __name__ == "__main__":
    unittest.main()
