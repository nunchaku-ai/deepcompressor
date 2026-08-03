# -*- coding: utf-8 -*-

import unittest

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.pipeline.config import LoRAConfig


def _parse_model(name: str):
    parser = DiffusionPtqRunConfig.get_parser()
    config, _ = parser.parse_args(
        [
            f"examples/diffusion/configs/model/{name}.yaml",
            "examples/diffusion/configs/svdquant/int4.yaml",
            "examples/diffusion/configs/svdquant/gptq.yaml",
        ]
    )
    return config


class DiffusionConfigTest(unittest.TestCase):
    def test_unset_calibration_batches_inherit_dataset_batch_size(self) -> None:
        config = _parse_model("pixart-sigma")
        targets = [
            config.quant.wgts.calib_range,
            config.quant.wgts.low_rank,
            config.quant.ipts.calib_range,
            config.quant.opts.calib_range,
            config.quant.smooth.proj,
            config.quant.smooth.attn,
        ]

        self.assertTrue(all(target.sample_batch_size == 256 for target in targets if target is not None))

    def test_legacy_flux_directory_identity_is_unchanged(self) -> None:
        config = _parse_model("flux.1-dev")

        self.assertEqual(
            config.quant.generate_default_dirname(),
            "skip.x.[[w]+tan+tn].w.[e+rs+rtp+s+tpi+tpo]"
            "-low.r32.i100.e.skip.[rc+tan+tn]"
            "-smth.proj.GridSearch.bn2.[AbsMax].lr.skip.[rc+tan+tn]"
            "-gptq-qdiff.128",
        )

    def test_lora_cache_identity_is_stable_and_complete(self) -> None:
        first = LoRAConfig(path="adapters/demo", weight_name="adapter.safetensors", alpha=0.75)
        same = LoRAConfig(path="adapters/demo", weight_name="adapter.safetensors", alpha=0.75)
        changed = LoRAConfig(path="adapters/demo", weight_name="adapter.safetensors", alpha=1.0)

        self.assertEqual(first.cache_identity, same.cache_identity)
        self.assertNotEqual(first.cache_identity, changed.cache_identity)
        self.assertEqual(len(first.cache_identity), 16)


if __name__ == "__main__":
    unittest.main()
