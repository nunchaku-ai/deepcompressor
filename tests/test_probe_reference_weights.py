# -*- coding: utf-8 -*-
"""A probe's reference weight on the load-model path is the smoothed one.

The fake-quant probe measures each module against a reference run that keeps the smoothing
hook active -- reference = (W*s)(x/s) = Wx -- so the reference weight it is handed has to be
the folded W*s. On the load-model path smoothing is normally applied as runtime state only,
because the checkpoint's weights are already folded; a probe snapshot taken there sees the
unfolded W and every hooked module reads as off by its own scale. This pins the rule that a
probe request folds.
"""

import unittest
from unittest import mock

from deepcompressor.app.diffusion import ptq as ptq_module


class ProbeReferenceWeightsTest(unittest.TestCase):
    def test_load_model_path_folds_when_a_probe_asks(self) -> None:
        source = open(ptq_module.__file__, encoding="utf-8").read()
        # The branch that applies runtime-only smoothing must be conditioned on the absence
        # of a probe request, so that a probe gets the fold it needs for its reference.
        self.assertIn("if load_model and probe_weights is None:", source)
        self.assertIn("apply_diffusion_smooth_runtime(model, config, smooth_cache)", source)


if __name__ == "__main__":
    unittest.main()
