# -*- coding: utf-8 -*-
"""--redraw over several measurements files: one page, checkpoints in file order, collisions refused."""

import unittest

from tools.diffusion.probe_fakequant import merge_measurements


def _payload(cid: str, samples=("0",), settings="x") -> dict:
    return {
        "metadata": {"settings": settings, "probed in": "1s"},
        "checkpoints": [{"id": cid, "label": cid, "path": f"runs/{cid}"}],
        "samples": [{"id": s, "label": s} for s in samples],
        "pairs": {cid: {s: {"summary": {}, "modules": []} for s in samples}},
    }


class MergeMeasurementsTest(unittest.TestCase):
    def test_single_file_is_returned_as_is(self):
        payload = _payload("a")
        self.assertIs(merge_measurements([payload]), payload)

    def test_two_files_share_one_page_in_order(self):
        merged = merge_measurements([_payload("a", settings="A"), _payload("b", settings="B")])
        self.assertEqual([c["id"] for c in merged["checkpoints"]], ["a", "b"])
        self.assertEqual(sorted(merged["pairs"]), ["a", "b"])
        self.assertEqual([s["id"] for s in merged["samples"]], ["0"])
        self.assertEqual(merged["metadata"]["settings"], "A; B")

    def test_duplicate_checkpoint_id_is_refused(self):
        with self.assertRaises(ValueError):
            merge_measurements([_payload("a"), _payload("a")])

    def test_different_samples_are_refused(self):
        with self.assertRaises(ValueError):
            merge_measurements([_payload("a", samples=("0",)), _payload("b", samples=("0", "7"))])


if __name__ == "__main__":
    unittest.main()
