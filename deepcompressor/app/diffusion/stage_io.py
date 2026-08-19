# -*- coding: utf-8 -*-
"""One stage's cached artifact: where it loads from, where the shared cache keeps it, where a run publishes it.

Every calibration stage resolves its input the same way -- an explicit load directory
first, the shared cache second, computed third -- and publishes its output the same way:
into the shared cache when allowed, then into the run's save directory, as a symlink to
whatever was loaded or saved rather than a copy whenever one exists. `StageArtifact` is
that protocol, once; the deliberate per-stage differences (the branch-only environment
gate, activation quantization's cache condition) stay at the call sites in `ptq`.
"""

import os
import typing as tp
from dataclasses import dataclass, field

from deepcompressor.app.diffusion.config import (
    DiffusionPtqCacheConfig,
    DiffusionQuantCacheConfig,
    DiffusionQuantConfig,
)
from deepcompressor.app.diffusion.dist import DistributedPtqContext, atomic_torch_save
from deepcompressor.app.diffusion.quant.stage_checkpoint import StageCheckpoint
from deepcompressor.utils import tools

__all__ = ["StageArtifact", "StageStore", "build_stage_checkpoints"]


def _link_cache_file(source: str, destination: str, destination_dir: str) -> None:
    """Create a relative cache symlink, accepting an existing link to the same file."""
    target = os.path.relpath(source, destination_dir)
    try:
        os.symlink(target, destination)
    except FileExistsError:
        try:
            same_file = os.path.samefile(source, destination)
        except OSError:
            same_file = False
        if not same_file:
            raise


@dataclass
class StageArtifact:
    """The paths one stage's result travels through, and the three moves between them.

    Args:
        noun (`str`):
            What the artifact is called in log lines, e.g. ``"smooth scales"``.
        load_path (`str`):
            The explicit checkpoint to prefer, usually under ``--load-from``. Empty when
            there is none.
        cache_path (`str`):
            The shared cache file for this stage. Empty when caching is off.
        cache_dirpath (`str`):
            The shared cache directory, created on first save.
        save_path (`str`):
            Where the run publishes the artifact. Empty when the run does not save.
        save_dirpath (`str`):
            The run's save directory, the base the published symlink is relative to.
        copy_on_save (`bool`):
            Whether publishing copies instead of linking.
        cache_read_only (`bool`):
            Whether the shared cache may only be read.
        publish_noun (`str`, *optional*, defaults to `""`):
            The noun publish log lines use when it differs from ``noun``.
    """

    noun: str
    load_path: str
    cache_path: str
    cache_dirpath: str
    save_path: str
    save_dirpath: str
    copy_on_save: bool
    cache_read_only: bool
    publish_noun: str = ""

    def resolve(self, dist: DistributedPtqContext) -> str:
        """The existing file to load this stage from: the explicit path, else the cache, else nothing."""
        if self.load_path and dist.path_exists(self.load_path):
            return self.load_path
        if self.cache_path and dist.path_exists(self.cache_path):
            return self.cache_path
        return ""

    def store(self, obj: tp.Any) -> str:
        """Save a computed result into the shared cache; the saved path, or empty when not storable."""
        if not (self.cache_path and self.cache_dirpath and not self.cache_read_only):
            return ""
        logger = tools.logging.getLogger(__name__)
        logger.info(f"- Saving {self.noun} to {self.cache_path}")
        os.makedirs(self.cache_dirpath, exist_ok=True)
        atomic_torch_save(obj, self.cache_path)
        return self.cache_path

    def publish(self, obj: tp.Any, load_from: str) -> None:
        """Put the artifact into the run's save directory: a symlink to ``load_from`` when one may be made."""
        if not self.save_path:
            return
        logger = tools.logging.getLogger(__name__)
        noun = self.publish_noun or self.noun
        if not self.copy_on_save and load_from:
            logger.info(f"- Linking {noun} to {self.save_path}")
            _link_cache_file(load_from, self.save_path, self.save_dirpath)
        else:
            logger.info(f"- Saving {noun} to {self.save_path}")
            atomic_torch_save(obj, self.save_path)


def build_stage_checkpoints(
    resume_dirpath: str,
    config: DiffusionQuantConfig,
    dist: DistributedPtqContext,
) -> dict[str, StageCheckpoint]:
    """One checkpoint per calibration pass, all under one directory.

    The fingerprint is the cache key the configuration already computes for its stages, which is
    exactly the question a resumed run needs answered: were the finished blocks produced by this
    quantization, or a different one. Reusing it means the two cannot drift apart.

    Args:
        resume_dirpath (`str`):
            Where to keep them. Empty disables the whole mechanism.
        config (`DiffusionQuantConfig`):
            The quantization configuration, read for its fingerprint.
        dist (`DistributedPtqContext`):
            Which rank this is; only the main one writes.

    Returns:
        `dict[str, StageCheckpoint]`:
            Keyed by pass name -- ``smooth``, ``lowrank``, ``wgts-range``, ``gptq``.
    """
    if not resume_dirpath:
        return {}
    fingerprint = "|".join(config.generate_dirnames()) if hasattr(config, "generate_dirnames") else repr(config)
    if getattr(config, "enabled_wgts", False) and getattr(config.wgts, "enabled_rotation", False):
        # The rotation changes every weight pass reads; a directory of blocks finished without
        # it must not be resumed with it.
        fingerprint += "|" + "|".join(config.wgts.rotation.generate_dirnames(prefix="w.rot"))
    return {
        stage: StageCheckpoint(
            os.path.join(resume_dirpath, stage),
            fingerprint,
            enabled=True,
            is_main_process=dist.is_main_process,
        )
        for stage in ("smooth", "lowrank", "wgts-range", "gptq")
    }


@dataclass
class StageStore:
    """Everything a run's calibration stages persist, in one place.

    The per-stage artifacts (what `resolve`/`store`/`publish` move around) and the
    per-pass block checkpoints (what a killed run resumes from) share their lifetime and
    their construction inputs, so one object carries both. The artifact factory reads the
    same path decisions `ptq` makes once -- load directory, shared cache, save directory.
    """

    load_path: DiffusionQuantCacheConfig | None
    cache: DiffusionPtqCacheConfig | None
    save_path: DiffusionQuantCacheConfig | None
    save_dirpath: str
    copy_on_save: bool
    cache_read_only: bool
    checkpoints: dict[str, StageCheckpoint] = field(default_factory=dict)

    def artifact(self, noun: str, stage: str, publish_noun: str = "") -> StageArtifact:
        """The artifact for one cached stage file: ``smooth``, ``wgts``, ``branch`` or ``acts``."""
        return StageArtifact(
            noun=noun,
            load_path=getattr(self.load_path, stage) if self.load_path else "",
            cache_path=getattr(self.cache.path, stage) if self.cache and self.cache.path else "",
            cache_dirpath=getattr(self.cache.dirpath, stage) if self.cache and self.cache.dirpath else "",
            save_path=getattr(self.save_path, stage) if self.save_path else "",
            save_dirpath=self.save_dirpath,
            copy_on_save=self.copy_on_save,
            cache_read_only=self.cache_read_only,
            publish_noun=publish_noun,
        )

    def checkpoint(self, name: str) -> StageCheckpoint | None:
        """The block checkpoint for one calibration pass, or `None` when not resumable."""
        return self.checkpoints.get(name)
