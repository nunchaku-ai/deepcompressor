# -*- coding: utf-8 -*-
"""A checkpoint written by four ranks has to be readable by two.

The point of resuming is that an interrupted run continues on whatever machine is free, and what
is free is rarely the same shape as what was busy. So the record cannot say anything about how the
work was divided -- not in the manifest, not in the filenames, not in the values.

That is easy to state and easy to lose: the moment a rank writes its own shard, or the manifest
records a world size, or a block's contribution depends on which rank calibrated it, the record
stops being portable and nothing says so until a resumed run produces different weights.

These drive the checkpoint the way the passes do -- interleaved writers standing in for ranks,
then a reader with a different number of them -- and check that what comes out is identical.
"""

import json
import os
import tempfile
import unittest

import torch

from deepcompressor.app.diffusion.quant.stage_checkpoint import StageCheckpoint

BLOCKS = [f"blocks.{index}" for index in range(12)]


def _contribution(block: str) -> dict[str, torch.Tensor]:
    """What a block produces. Deterministic from its name, never from who calibrated it."""
    seed = sum(ord(character) for character in block)
    generator = torch.Generator().manual_seed(seed)
    return {f"{block}.{name}": torch.randn(4, generator=generator) for name in ("attn", "ffn")}


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dirpath = os.path.join(self._dir.name, "stage")

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _run(self, blocks, world_size: int, fingerprint: str = "fp") -> StageCheckpoint:
        """One pass over some blocks, divided over `world_size` writers.

        Only the main process writes; the others follow along so that every rank agrees on which
        blocks are done. That agreement is not cosmetic -- ranks that disagreed would take
        different paths and deadlock at the next collective.
        """
        ranks = [
            StageCheckpoint(self.dirpath, fingerprint, is_main_process=(rank == 0)) for rank in range(world_size)
        ]
        for index, block in enumerate(blocks):
            produced = _contribution(block)
            for rank, checkpoint in enumerate(ranks):
                # Whichever rank owned the block, every rank ends up holding the merged result --
                # which is what the real passes do before recording.
                del rank
                checkpoint.record(block, produced)
            del index
        return ranks[0]


class PortabilityTest(_Case):
    def test_four_ranks_write_it_and_two_ranks_read_it(self) -> None:
        self._run(BLOCKS[:6], world_size=4)
        resumed = StageCheckpoint(self.dirpath, "fp")
        self.assertEqual(resumed.completed, BLOCKS[:6])
        for key, value in resumed.load_all().items():
            self.assertTrue(torch.equal(value, _contribution(key.rsplit(".", 1)[0])[key]), key)

    def test_half_on_four_ranks_and_half_on_two_equals_all_on_one(self) -> None:
        """The requirement outright, end to end."""
        self._run(BLOCKS[:6], world_size=4)
        self._run(BLOCKS[6:], world_size=2)
        split = StageCheckpoint(self.dirpath, "fp").load_all()

        with tempfile.TemporaryDirectory() as other:
            serial = StageCheckpoint(os.path.join(other, "stage"), "fp")
            for block in BLOCKS:
                serial.record(block, _contribution(block))
            whole = serial.load_all()

        self.assertEqual(sorted(split), sorted(whole))
        for key in whole:
            self.assertTrue(torch.equal(split[key], whole[key]), f"{key} differs between the two runs")

    def test_the_order_blocks_were_finished_in_survives(self) -> None:
        self._run(BLOCKS[:6], world_size=4)
        self._run(BLOCKS[6:], world_size=2)
        self.assertEqual(StageCheckpoint(self.dirpath, "fp").completed, BLOCKS)

    def test_a_second_pass_does_not_redo_the_first(self) -> None:
        self._run(BLOCKS[:6], world_size=4)
        resumed = StageCheckpoint(self.dirpath, "fp")
        self.assertEqual([block for block in BLOCKS if not resumed.has(block)], BLOCKS[6:])


class NoRankInTheRecordTest(_Case):
    def test_the_files_are_named_after_blocks_and_nothing_else(self) -> None:
        self._run(BLOCKS[:4], world_size=4)
        names = sorted(os.listdir(self.dirpath))
        self.assertEqual(names, ["blocks.0.pt", "blocks.1.pt", "blocks.2.pt", "blocks.3.pt", "manifest.json"])

    def test_the_same_files_appear_whatever_the_world_size(self) -> None:
        self._run(BLOCKS[:4], world_size=4)
        four = sorted(os.listdir(self.dirpath))
        with tempfile.TemporaryDirectory() as other:
            checkpoint = StageCheckpoint(os.path.join(other, "stage"), "fp")
            for block in BLOCKS[:4]:
                checkpoint.record(block, _contribution(block))
            one = sorted(os.listdir(os.path.join(other, "stage")))
        self.assertEqual(four, one)

    def test_the_manifest_records_only_what_is_done(self) -> None:
        self._run(BLOCKS[:4], world_size=4)
        with open(os.path.join(self.dirpath, "manifest.json")) as file:
            manifest = json.load(file)
        self.assertEqual(sorted(manifest), ["completed", "fingerprint"])


class WrongCheckpointTest(_Case):
    def test_resuming_a_different_quantization_is_refused(self) -> None:
        self._run(BLOCKS[:4], world_size=4, fingerprint="int4")
        with self.assertRaises(RuntimeError):
            StageCheckpoint(self.dirpath, "nvfp4")


if __name__ == "__main__":
    unittest.main()
