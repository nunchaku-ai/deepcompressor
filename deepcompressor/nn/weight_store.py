# -*- coding: utf-8 -*-
"""Weights as a store on disk, materialized one layer at a time.

A rank quantizing a model does not need the model's weights in memory. The calibration
passes visit one block at a time and replay it from cached activations, so the parameters a
rank actually reads or writes at any moment are one block's. What forced the whole model
into every rank's heap was the loading path: safetensors are copied tensor by tensor into
private anonymous memory, and N ranks make N identical 60-something-GiB copies before the
first pass has run.

This module keeps the checkpoint where it already is -- on disk -- and gives the passes a
window onto it:

- ``attach`` swaps a loaded module's parameters for memory-mapped views of the checkpoint
  files. The pages are file-backed and shared: every rank mapping the same shard reads the
  same physical memory, and the kernel reclaims it under pressure. The anonymous copies the
  loader made are freed by the swap.
- ``materialize`` clones one layer's views into private memory ahead of a pass that will
  rewrite them. The mappings are private (``MAP_PRIVATE``), so even an unmaterialized write
  is safe -- it privatizes pages one at a time rather than corrupting the file -- but a pass
  that knows it mutates says so and pays for exactly one layer.
- ``writeback`` persists a mutated layer to a scratch overlay on disk, one file per layer
  per stage, written whole and renamed into place so a reader never sees a half-written
  shard.
- ``restore`` swaps a layer back to views -- of the newest version of each tensor, which
  after a writeback is the scratch file rather than the original shard. The private copy is
  freed. This is what keeps residency's round trips from slowly privatizing the model: a
  block moved to the device and back would otherwise return as a fresh anonymous copy.

The overlay reads like a stack of transparencies: the original checkpoint at the bottom,
one scratch directory per stage above it in the order the stages run, and a tensor resolves
to the topmost file that has it. Nothing is ever written to the original checkpoint, so any
prefix of the pipeline can be re-run by deleting scratch directories.

The scratch files double as block-level progress: a stage that finds its layer file already
present can skip the layer, which is what turns a mid-stage crash from "redo the stage"
into "redo the layer it died in".
"""

import json
import os
import shutil
import struct
import typing as tp

import torch
import torch.nn as nn

__all__ = ["WeightStore"]

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


class _TensorRecord(tp.NamedTuple):
    """Where one version of one tensor lives on disk."""

    path: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    byte_offset: int


def _read_safetensors_index(path: str) -> dict[str, _TensorRecord]:
    """Index one safetensors file: tensor name to dtype, shape and absolute byte offset."""
    with open(path, "rb") as file:
        (header_size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_size))
    data_start = 8 + header_size
    index: dict[str, _TensorRecord] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = _SAFETENSORS_DTYPES.get(info["dtype"])
        if dtype is None:
            raise NotImplementedError(f"safetensors dtype {info['dtype']} for tensor {name}")
        index[name] = _TensorRecord(
            path=path,
            dtype=dtype,
            shape=tuple(info["shape"]),
            byte_offset=data_start + info["data_offsets"][0],
        )
    return index


class WeightStore:
    """The checkpoint on disk, a scratch overlay per stage, and views into both.

    Args:
        checkpoint_files (`Sequence[str]`):
            The original safetensors shards. Never written to.
        scratch_dir (`str`):
            Directory for the per-stage overlays. Created on first writeback.
        stages (`Sequence[str]`):
            Stage names in the order they run. A later stage's file for a tensor shadows
            an earlier stage's, which shadows the checkpoint. Required rather than defaulted:
            the names have to match the passes that write them, which the store cannot know,
            and a default that silently disagreed would send every writeback to an overlay
            no later stage reads.
    """

    def __init__(
        self,
        checkpoint_files: tp.Sequence[str],
        scratch_dir: str,
        stages: tp.Sequence[str],
    ) -> None:
        self.checkpoint_files = [os.path.abspath(path) for path in checkpoint_files]
        self.scratch_dir = os.path.abspath(scratch_dir)
        self.stages = tuple(stages)
        #: name -> newest record, rebuilt by ``refresh``.
        self._index: dict[str, _TensorRecord] = {}
        #: file path -> (inode, mapped storage). The inode is what detects a writeback from
        #: another rank: the rename replaces the file, so the path stays and the inode moves.
        self._storages: dict[str, tuple[int, torch.UntypedStorage]] = {}
        #: data_ptrs of live file-backed storages, to tell a view from a private copy.
        self._file_ptrs: set[int] = set()
        self.refresh()

    # ------------------------------------------------------------------ index and views --

    def refresh(self) -> None:
        """Rebuild the name index from the checkpoint and whatever scratch files exist.

        Cheap enough to call at every layer boundary: it reads file headers, not tensors,
        and drops cached mappings only for files whose inode changed.
        """
        index: dict[str, _TensorRecord] = {}
        for path in self.checkpoint_files:
            index.update(_read_safetensors_index(path))
        for stage in self.stages:
            stage_dir = os.path.join(self.scratch_dir, stage)
            if not os.path.isdir(stage_dir):
                continue
            for entry in sorted(os.listdir(stage_dir)):
                if entry.endswith(".safetensors"):
                    index.update(_read_safetensors_index(os.path.join(stage_dir, entry)))
        self._index = index
        for path, (inode, storage) in list(self._storages.items()):
            try:
                current = os.stat(path).st_ino
            except FileNotFoundError:
                current = -1
            if current != inode:
                self._file_ptrs.discard(storage.data_ptr())
                del self._storages[path]

    def _storage(self, path: str) -> torch.UntypedStorage:
        stat = os.stat(path)
        cached = self._storages.get(path)
        if cached is not None and cached[0] == stat.st_ino:
            return cached[1]
        # shared=False maps MAP_PRIVATE: reads share the page cache across every rank
        # mapping this file, writes privatize a page in this process without touching it.
        storage = torch.UntypedStorage.from_file(path, False, stat.st_size)
        self._storages[path] = (stat.st_ino, storage)
        self._file_ptrs.add(storage.data_ptr())
        return storage

    def view(self, name: str) -> torch.Tensor:
        """A memory-mapped view of the newest version of a tensor. Do not write to it."""
        record = self._index[name]
        itemsize = torch.empty(0, dtype=record.dtype).element_size()
        if record.byte_offset % itemsize:
            raise NotImplementedError(f"tensor {name} is not aligned to its element size in {record.path}")
        tensor = torch.empty(0, dtype=record.dtype)
        tensor.set_(self._storage(record.path), record.byte_offset // itemsize, record.shape)
        return tensor

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def is_view(self, tensor: torch.Tensor) -> bool:
        """Whether a tensor is one of this store's file-backed views."""
        return tensor.device.type == "cpu" and tensor.untyped_storage().data_ptr() in self._file_ptrs

    # ----------------------------------------------------------------------- module ops --

    def attach(self, module: nn.Module, prefix: str = "", *, verify: bool = False) -> tuple[int, list[str]]:
        """Swap a module's parameters for file-backed views, freeing the loaded copies.

        A parameter whose name, dtype or shape does not match the store is left alone and
        reported, not treated as an error: heads and embeddings a model keeps resident, or
        tensors a loader renamed, simply stay as they are.

        Args:
            module (`nn.Module`):
                The module whose parameters to rebase. Must be on the host.
            prefix (`str`):
                The module's name in the store's namespace, for a non-root module.
            verify (`bool`):
                Compare each view against the loaded value before swapping, and refuse a
                mismatch. Costs one read of the layer from disk; the guard against a
                checkpoint that is not the one the loader actually loaded (a converted
                dtype, a resumed fine-tune).

        Returns:
            `tuple[int, list[str]]`:
                How many tensors were swapped, and the names that were left alone.
        """
        swapped, skipped = 0, []
        for name, parameter in module.named_parameters(prefix=prefix, recurse=True):
            record = self._index.get(name)
            if record is None or record.dtype != parameter.dtype or record.shape != tuple(parameter.shape):
                skipped.append(name)
                continue
            if parameter.device.type != "cpu":
                skipped.append(name)
                continue
            view = self.view(name)
            if verify and not torch.equal(view, parameter.data):
                raise ValueError(
                    f"checkpoint tensor {name} differs from the loaded parameter; "
                    "the store would silently revert whatever changed it"
                )
            parameter.data = view
            swapped += 1
        return swapped, skipped

    def materialize(self, module: nn.Module) -> None:
        """Clone a module's file-backed views into private memory, ahead of mutation."""
        for parameter in module.parameters(recurse=True):
            if self.is_view(parameter.data):
                parameter.data = parameter.data.clone()

    def writeback(self, module: nn.Module, *, stage: str, layer: str, prefix: str = "") -> str:
        """Persist one layer's current parameters to the stage's scratch overlay.

        The file is written complete under a temporary name and renamed into place, so a
        concurrent reader sees either the old version or the new one, never a torn write.
        Call ``refresh`` (on every rank) afterwards to fold the new file into the index.

        Args:
            module (`nn.Module`):
                The layer to persist, with the mutated parameters in it.
            stage (`str`):
                Which overlay to write to. Must be one of the store's stages.
            layer (`str`):
                The layer's name, which names the file and so the unit of resume.
            prefix (`str`):
                The layer's name in the store's namespace, usually equal to ``layer``.

        Returns:
            `str`:
                The path written.
        """
        if stage not in self.stages:
            raise ValueError(f"stage {stage!r} is not one of {self.stages}")
        from safetensors.torch import save_file

        tensors = {
            name: parameter.data.detach().to("cpu").contiguous()
            for name, parameter in module.named_parameters(prefix=prefix or layer, recurse=True)
        }
        stage_dir = os.path.join(self.scratch_dir, stage)
        os.makedirs(stage_dir, exist_ok=True)
        path = os.path.join(stage_dir, f"{layer}.safetensors")
        temporary = path + ".tmp"
        save_file(tensors, temporary)
        os.replace(temporary, path)
        return path

    def restore(self, module: nn.Module, prefix: str = "") -> int:
        """Swap a module's parameters back to views of their newest on-disk version.

        This is the release half of a layer visit: after a writeback (and a refresh) the
        views resolve to the scratch file just written, so the private copy -- or the
        anonymous copy a device round trip created -- is freed without losing the mutation.

        Returns:
            `int`:
                How many tensors are views after the call.
        """
        count = 0
        for name, parameter in module.named_parameters(prefix=prefix, recurse=True):
            record = self._index.get(name)
            if (
                record is not None
                and record.dtype == parameter.dtype
                and record.shape == tuple(parameter.shape)
                and parameter.device.type == "cpu"
            ):
                parameter.data = self.view(name)
                count += 1
        return count

    # ----------------------------------------------------------------------- progress --

    def completed_layers(self, stage: str) -> set[str]:
        """The layers a stage has already written, by scanning its overlay directory."""
        stage_dir = os.path.join(self.scratch_dir, stage)
        if not os.path.isdir(stage_dir):
            return set()
        return {entry[: -len(".safetensors")] for entry in os.listdir(stage_dir) if entry.endswith(".safetensors")}

    def drop_stage(self, stage: str) -> None:
        """Delete one stage's overlay, reverting its layers to the version below."""
        shutil.rmtree(os.path.join(self.scratch_dir, stage), ignore_errors=True)
        self.refresh()
