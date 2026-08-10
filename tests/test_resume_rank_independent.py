# -*- coding: utf-8 -*-
"""A run interrupted on four ranks has to be finishable on two.

That is the requirement this whole mechanism exists for, and it is not free: it holds only while
what a pass writes says nothing about how the work was divided. A checkpoint that recorded its
world size, or that kept one file per rank, or that merged shards by position rather than by
module name, would all pass every other test here and fail this one -- silently, by resuming into
a state that never existed.

So these drive the checkpoint the way the two runs would: some blocks recorded under one world
size, the rest under another, and the result compared against the same blocks done in one go.
"""

import os
import tempfile
import unittest

import torch

from deepcompressor.app.diffusion.quant.stage_checkpoint import StageCheckpoint

BLOCKS = [f"blocks.{index}" for index in range(8)]


def _produced(block: str) -> dict[str, torch.Tensor]:
    """What a block contributes: keyed by module name, and the same whoever computed it."""
    index = int(block.rsplit(".", 1)[1])
    torch.manual_seed(index)
    return {f"{block}.{name}": torch.randn(4) for name in ("attn", "ffn")}


class ResumeAcrossWorldSizesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _path(self, name: str) -> str:
        return os.path.join(self._dir.name, name)

    def _run(self, dirpath: str, blocks, world_size: int) -> None:
        """One run: every rank walks the blocks, only the main one writes."""
        ranks = [
            StageCheckpoint(dirpath, "fp", is_main_process=(rank == 0)) for rank in range(world_size)
        ]
        for block in blocks:
            for rank, checkpoint in enumerate(ranks):
                if not checkpoint.has(block):
                    checkpoint.record(block, _produced(block))
                del rank

    def test_four_ranks_then_two_matches_one_run_of_one(self) -> None:
        """The requirement outright."""
        split = self._path("split")
        self._run(split, BLOCKS[:5], world_size=4)
        # A fresh set of ranks, fewer of them, picking up where the first left off.
        resumed = StageCheckpoint(split, "fp")
        self.assertEqual(resumed.completed, BLOCKS[:5], "the second run did not see the first's work")
        self._run(split, BLOCKS, world_size=2)

        whole = self._path("whole")
        self._run(whole, BLOCKS, world_size=1)

        after_split = StageCheckpoint(split, "fp").load_all()
        after_whole = StageCheckpoint(whole, "fp").load_all()
        self.assertEqual(sorted(after_split), sorted(after_whole), "the two runs produced different modules")
        for key in after_whole:
            self.assertTrue(torch.equal(after_split[key], after_whole[key]), f"{key} differs")

    def test_the_second_run_only_does_what_is_left(self) -> None:
        """Otherwise resuming is just restarting with extra steps."""
        split = self._path("split")
        self._run(split, BLOCKS[:5], world_size=4)
        before = {block: os.path.getmtime(os.path.join(split, f"{block}.pt")) for block in BLOCKS[:5]}
        self._run(split, BLOCKS, world_size=2)
        for block, mtime in before.items():
            self.assertEqual(
                os.path.getmtime(os.path.join(split, f"{block}.pt")), mtime, f"{block} was recomputed"
            )

    def test_every_block_is_present_once_however_it_was_divided(self) -> None:
        split = self._path("split")
        self._run(split, BLOCKS[:3], world_size=4)
        self._run(split, BLOCKS[:6], world_size=3)
        self._run(split, BLOCKS, world_size=2)
        self.assertEqual(StageCheckpoint(split, "fp").completed, BLOCKS)

    def test_the_directory_holds_one_file_per_block_and_not_per_rank(self) -> None:
        """A per-rank file would read back differently under a different world size."""
        split = self._path("split")
        self._run(split, BLOCKS[:4], world_size=4)
        files = sorted(name for name in os.listdir(split) if name.endswith(".pt"))
        self.assertEqual(files, [f"{block}.pt" for block in BLOCKS[:4]])

    def test_a_worker_rank_never_writes_even_when_it_is_first(self) -> None:
        dirpath = self._path("workers")
        for rank in (1, 2, 3):
            StageCheckpoint(dirpath, "fp", is_main_process=False).record("blocks.0", _produced("blocks.0"))
        self.assertFalse(os.path.exists(dirpath))


if __name__ == "__main__":
    unittest.main()
