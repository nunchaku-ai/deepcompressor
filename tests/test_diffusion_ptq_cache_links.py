# -*- coding: utf-8 -*-

import os
from pathlib import Path
import tempfile
import unittest

from deepcompressor.app.diffusion.ptq import _link_cache_file


class DiffusionPtqCacheLinkTest(unittest.TestCase):
    def test_reuses_existing_link_to_same_cache_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "cache" / "smooth.pt"
            destination_dir = root / "output"
            source.parent.mkdir()
            destination_dir.mkdir()
            source.write_bytes(b"cache")
            destination = destination_dir / "smooth.pt"

            _link_cache_file(str(source), str(destination), str(destination_dir))
            _link_cache_file(str(source), str(destination), str(destination_dir))

            self.assertTrue(destination.is_symlink())
            self.assertTrue(os.path.samefile(source, destination))

    def test_rejects_existing_link_to_different_cache_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "cache-a.pt"
            other = root / "cache-b.pt"
            destination_dir = root / "output"
            destination_dir.mkdir()
            source.write_bytes(b"a")
            other.write_bytes(b"b")
            destination = destination_dir / "smooth.pt"
            destination.symlink_to(other)

            with self.assertRaises(FileExistsError):
                _link_cache_file(str(source), str(destination), str(destination_dir))


if __name__ == "__main__":
    unittest.main()
