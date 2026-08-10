# -*- coding: utf-8 -*-
"""Keeping what a calibration pass has finished, so a run that dies resumes instead of restarting.

A pass over a model's blocks takes hours and, until it reaches the last block, produces nothing
that outlives the process. On a shared machine that is the wrong bet: a neighbour taking the card
at the fortieth block of forty-six costs the whole pass. What each block produced was correct and
complete the moment it was produced -- it just had nowhere to go.

So each block's result is written as it is finished, and a manifest names the blocks that are
done. A run that starts and finds a manifest skips those blocks and calibrates the rest.

Three things make the record safe to trust.

**The manifest is written after the block file, never before.** A crash between the two leaves a
block file that no manifest mentions, which the next run recalculates -- wasteful and correct. The
other order would leave a manifest promising a file that is absent or half-written, which is
neither.

**It is keyed by module name and holds no rank.** The point of that is not tidiness: a pass
divided over four ranks and a pass divided over two produce the same values for the same modules,
so a checkpoint written by one has to be readable by the other. Only the main process writes, and
what it writes is the merged result, so the file cannot record how the work happened to be split.

**A checkpoint from a different configuration is refused rather than used.** The fingerprint is
what a resumed run checks itself against; a mismatch means the blocks already "done" were done for
a different model or a different quantization, and continuing would silently mix the two.
"""

import json
import os
import typing as tp

import torch

__all__ = ["StageCheckpoint"]


class StageCheckpoint:
    """The finished blocks of one calibration pass, on disk.

    Args:
        dirpath (`str`):
            Where this pass keeps its blocks. One directory per pass, so a pass can be resumed
            or discarded without touching the others.
        fingerprint (`str`):
            What the checkpoint was produced for. A run whose fingerprint differs is refused.
        enabled (`bool`, *optional*, defaults to `True`):
            Whether to keep anything at all. Disabled, every method is a no-op and the pass runs
            as it did before this existed.
        is_main_process (`bool`, *optional*, defaults to `True`):
            Whether this rank writes. The others read what it wrote, after a barrier.
    """

    MANIFEST = "manifest.json"

    def __init__(
        self,
        dirpath: str,
        fingerprint: str,
        *,
        enabled: bool = True,
        is_main_process: bool = True,
    ) -> None:
        self.dirpath = dirpath
        self.fingerprint = fingerprint
        self.enabled = bool(enabled and dirpath)
        self.is_main_process = is_main_process
        self._completed: list[str] = []
        if self.enabled:
            self._completed = self._read_manifest()

    # region reading

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.dirpath, self.MANIFEST)

    def _read_manifest(self) -> list[str]:
        """The blocks a previous run finished, or nothing if there was no previous run."""
        if not os.path.isfile(self.manifest_path):
            return []
        with open(self.manifest_path) as file:
            manifest = json.load(file)
        recorded = manifest.get("fingerprint", "")
        if recorded != self.fingerprint:
            raise RuntimeError(
                f"the checkpoint in {self.dirpath} was written for a different configuration "
                f"({recorded!r}, this run is {self.fingerprint!r}). Resuming would mix results "
                "from two quantizations. Point --resume-dir somewhere else, or delete it."
            )
        return list(manifest.get("completed", []))

    @property
    def completed(self) -> list[str]:
        """Which blocks a previous run finished, in the order it finished them."""
        return list(self._completed)

    def has(self, block: str) -> bool:
        return block in self._completed

    def load(self, block: str) -> dict[str, tp.Any]:
        """What a finished block produced."""
        return torch.load(self._block_path(block), map_location="cpu", weights_only=False)

    def load_all(self) -> dict[str, tp.Any]:
        """Everything the finished blocks produced, merged the way the pass would have built it."""
        merged: dict[str, tp.Any] = {}
        for block in self._completed:
            merged.update(self.load(block))
        return merged

    # endregion
    # region writing

    def _block_path(self, block: str) -> str:
        # A block name is a module path and contains dots but no separators, so it is already a
        # filename. Anything else would have to be escaped, and would stop being readable.
        return os.path.join(self.dirpath, f"{block}.pt")

    def record(self, block: str, produced: dict[str, tp.Any]) -> None:
        """Keep what a block produced, and only then say that it is done.

        Args:
            block (`str`):
                The block's name, which is what the manifest lists.
            produced (`dict[str, Any]`):
                What this block contributed, keyed by module name -- not by rank, and merged
                across ranks before it gets here.
        """
        if not self.enabled or block in self._completed:
            return
        if self.is_main_process:
            os.makedirs(self.dirpath, exist_ok=True)
            path = self._block_path(block)
            pending = f"{path}.pending"
            torch.save(produced, pending)
            os.replace(pending, path)
            # Only now is the block done. A crash before this line leaves a file nothing points
            # at; a crash after it leaves a file the manifest correctly promises.
            self._completed.append(block)
            self._write_manifest()
        else:
            self._completed.append(block)

    def _write_manifest(self) -> None:
        pending = f"{self.manifest_path}.pending"
        with open(pending, "w") as file:
            json.dump({"fingerprint": self.fingerprint, "completed": self._completed}, file, indent=2)
        os.replace(pending, self.manifest_path)

    # endregion
