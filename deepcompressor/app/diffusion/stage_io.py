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
from dataclasses import dataclass

from deepcompressor.app.diffusion.dist import DistributedPtqContext, atomic_torch_save
from deepcompressor.utils import tools

__all__ = ["StageArtifact"]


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
