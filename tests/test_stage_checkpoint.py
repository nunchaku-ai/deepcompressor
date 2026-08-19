# -*- coding: utf-8 -*-
"""What a calibration pass has finished has to survive the process that finished it.

A pass over a model's blocks takes hours and, until the last block, produces nothing that outlives
the run. On a shared machine that is the wrong bet -- a neighbour taking the card at the fortieth
block of forty-six costs the whole pass, though every block before it was correct and complete.

These check the three properties a resumed run rests on: that a crash cannot leave the manifest
promising something that is not there, that the record says nothing about how many ranks produced
it, and that a checkpoint from a different configuration is refused rather than mixed in.
"""

import json
import os
import tempfile
import types
import unittest

import torch

from deepcompressor.app.diffusion.quant.stage_checkpoint import StageCheckpoint


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dirpath = os.path.join(self._dir.name, "lowrank")

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _checkpoint(self, fingerprint: str = "fp", **kwargs) -> StageCheckpoint:
        return StageCheckpoint(self.dirpath, fingerprint, **kwargs)


class RecordingTest(_Case):
    def test_a_recorded_block_is_readable_by_the_next_run(self) -> None:
        first = self._checkpoint()
        first.record("blocks.0", {"blocks.0.attn": torch.ones(2)})
        resumed = self._checkpoint()
        self.assertEqual(resumed.completed, ["blocks.0"])
        self.assertTrue(torch.equal(resumed.load_all()["blocks.0.attn"], torch.ones(2)))

    def test_blocks_come_back_in_the_order_they_were_finished(self) -> None:
        checkpoint = self._checkpoint()
        for index in range(4):
            checkpoint.record(f"blocks.{index}", {f"blocks.{index}.attn": torch.tensor([float(index)])})
        self.assertEqual(self._checkpoint().completed, [f"blocks.{i}" for i in range(4)])

    def test_recording_a_block_twice_does_not_duplicate_it(self) -> None:
        checkpoint = self._checkpoint()
        checkpoint.record("blocks.0", {"a": torch.ones(1)})
        checkpoint.record("blocks.0", {"a": torch.zeros(1)})
        self.assertEqual(checkpoint.completed, ["blocks.0"])
        self.assertTrue(torch.equal(checkpoint.load_all()["a"], torch.ones(1)), "the first record won")

    def test_nothing_is_kept_when_it_is_disabled(self) -> None:
        checkpoint = self._checkpoint(enabled=False)
        checkpoint.record("blocks.0", {"a": torch.ones(1)})
        self.assertEqual(checkpoint.completed, [])
        self.assertFalse(os.path.exists(self.dirpath))

    def test_everything_merges_the_way_the_pass_would_have_built_it(self) -> None:
        checkpoint = self._checkpoint()
        checkpoint.record("blocks.0", {"blocks.0.a": torch.ones(1)})
        checkpoint.record("blocks.1", {"blocks.1.a": torch.zeros(1)})
        self.assertEqual(sorted(checkpoint.load_all()), ["blocks.0.a", "blocks.1.a"])


class DurabilityTest(_Case):
    def test_a_block_file_no_manifest_mentions_is_ignored(self) -> None:
        """A crash between writing the file and committing it: wasteful to redo, never wrong."""
        checkpoint = self._checkpoint()
        checkpoint.record("blocks.0", {"a": torch.ones(1)})
        torch.save({"b": torch.ones(1)}, os.path.join(self.dirpath, "blocks.1.pt"))
        self.assertEqual(self._checkpoint().completed, ["blocks.0"], "an uncommitted block was trusted")

    def test_the_manifest_never_names_a_block_before_its_file_exists(self) -> None:
        """The property that makes the order safe, checked rather than assumed."""
        checkpoint = self._checkpoint()
        checkpoint.record("blocks.0", {"a": torch.ones(1)})
        with open(checkpoint.manifest_path) as file:
            named = json.load(file)["completed"]
        for block in named:
            self.assertTrue(os.path.isfile(os.path.join(self.dirpath, f"{block}.pt")), block)

    def test_no_manifest_means_a_fresh_start_rather_than_an_error(self) -> None:
        self.assertEqual(self._checkpoint().completed, [])

    def test_nothing_is_left_half_written(self) -> None:
        checkpoint = self._checkpoint()
        checkpoint.record("blocks.0", {"a": torch.ones(1)})
        leftovers = [name for name in os.listdir(self.dirpath) if name.endswith(".pending")]
        self.assertEqual(leftovers, [])


class FingerprintTest(_Case):
    def test_a_checkpoint_from_another_configuration_is_refused(self) -> None:
        self._checkpoint(fingerprint="int4").record("blocks.0", {"a": torch.ones(1)})
        with self.assertRaises(RuntimeError) as caught:
            self._checkpoint(fingerprint="nvfp4")
        self.assertIn("different configuration", str(caught.exception))

    def test_the_message_says_what_to_do_about_it(self) -> None:
        self._checkpoint(fingerprint="int4").record("blocks.0", {"a": torch.ones(1)})
        with self.assertRaises(RuntimeError) as caught:
            self._checkpoint(fingerprint="nvfp4")
        self.assertIn("delete", str(caught.exception).lower())

    def test_the_same_configuration_resumes(self) -> None:
        self._checkpoint(fingerprint="int4").record("blocks.0", {"a": torch.ones(1)})
        self.assertEqual(self._checkpoint(fingerprint="int4").completed, ["blocks.0"])


class RankIndependenceTest(_Case):
    """Four ranks write it, two ranks read it. That has to be the same file either way."""

    def test_only_the_main_process_writes(self) -> None:
        worker = self._checkpoint(is_main_process=False)
        worker.record("blocks.0", {"a": torch.ones(1)})
        self.assertFalse(os.path.exists(self.dirpath), "a worker rank wrote to the checkpoint")

    def test_a_worker_still_tracks_what_is_done_so_the_ranks_stay_in_step(self) -> None:
        """Ranks that disagreed about which blocks to skip would deadlock at the next collective."""
        worker = self._checkpoint(is_main_process=False)
        worker.record("blocks.0", {"a": torch.ones(1)})
        self.assertEqual(worker.completed, ["blocks.0"])

    def test_what_four_ranks_wrote_is_what_two_ranks_read(self) -> None:
        """The requirement outright: the record carries no trace of how the work was divided."""
        four = self._checkpoint()
        for index in range(3):
            four.record(f"blocks.{index}", {f"blocks.{index}.a": torch.tensor([float(index)])})
        two = self._checkpoint()
        self.assertEqual(two.completed, four.completed)
        self.assertEqual(sorted(two.load_all()), sorted(four.load_all()))

    def test_the_manifest_holds_no_rank_and_no_world_size(self) -> None:
        checkpoint = self._checkpoint()
        checkpoint.record("blocks.0", {"a": torch.ones(1)})
        with open(checkpoint.manifest_path) as file:
            text = file.read().lower()
        for word in ("rank", "world", "gpu", "device"):
            self.assertNotIn(word, text, f"the manifest records {word}")


def _struct(num_blocks: int):
    """A model struct that knows only how many blocks it has, which is all a resume asks it."""
    from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct

    class _Struct(DiffusionModelStruct):
        @property
        def num_blocks(self) -> int:
            return num_blocks

        @property
        def block_structs(self) -> list:
            return []

        def get_prev_module_keys(self) -> list[str]:
            return []

        def get_post_module_keys(self) -> list[str]:
            return []

        def _get_iter_block_activations_args(self, *args, **kwargs):
            raise AssertionError("a resumed pass should not be collecting activations")

    return object.__new__(_Struct)


class StageWideEntryTest(unittest.TestCase):
    """A cache rebuilt from a checkpoint has to be the cache, not most of it.

    The smoothing cache carries one entry that is not a block's: whether projections were fused,
    written once after the last block. No block's record contains it, so a cache rebuilt from the
    records alone arrives without it -- and the pass then reads the default, compares it against
    the setting, and stops the run on an assertion. Which is the checkpoint being wrong about what
    it holds, not the setting being wrong.
    """

    def _resume(self, fuse: bool, held: dict) -> dict:
        from deepcompressor.app.diffusion.quant.smooth import smooth_diffusion

        model = _struct(len(held))
        config = types.SimpleNamespace(
            smooth=types.SimpleNamespace(
                enabled_attn=False,
                enabled_proj=True,
                proj=types.SimpleNamespace(fuse_when_possible=fuse),
            )
        )
        with tempfile.TemporaryDirectory() as dirpath:
            checkpoint = StageCheckpoint(dirpath, "f")
            for name, payload in held.items():
                checkpoint.record(name, payload)
            return smooth_diffusion(model, config, checkpoint=StageCheckpoint(dirpath, "f"))

    def test_the_entry_comes_back_when_the_cache_is_rebuilt(self) -> None:
        for fuse in (True, False):
            with self.subTest(fuse=fuse):
                cache = self._resume(fuse, {"blocks.0": {"a": torch.ones(2)}})
                self.assertEqual(cache["proj.fuse_when_possible"], fuse)

    def test_the_blocks_come_back_too(self) -> None:
        """The entry is restored beside what the checkpoint holds, not instead of it."""
        cache = self._resume(False, {"blocks.0": {"a": torch.ones(2)}, "blocks.1": {"b": torch.zeros(2)}})
        self.assertEqual(sorted(k for k in cache if not k.startswith("proj.")), ["a", "b"])

    def test_a_run_that_does_not_smooth_projections_gains_nothing(self) -> None:
        """Nothing reads the entry then, and inventing it would be inventing a fact."""
        from deepcompressor.app.diffusion.quant.smooth import smooth_diffusion

        model = _struct(1)
        config = types.SimpleNamespace(
            smooth=types.SimpleNamespace(
                enabled_attn=False,
                enabled_proj=False,
                proj=types.SimpleNamespace(fuse_when_possible=False),
            )
        )
        with tempfile.TemporaryDirectory() as dirpath:
            checkpoint = StageCheckpoint(dirpath, "f")
            checkpoint.record("blocks.0", {"a": torch.ones(2)})
            cache = smooth_diffusion(
                model, config, checkpoint=StageCheckpoint(dirpath, "f")
            )
        self.assertNotIn("proj.fuse_when_possible", cache)


if __name__ == "__main__":
    unittest.main()
