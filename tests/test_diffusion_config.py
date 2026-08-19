# -*- coding: utf-8 -*-

import dataclasses
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import torch

from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
from deepcompressor.app.diffusion.dataset.calib import DiffusionCalibCacheLoaderConfig
from deepcompressor.app.diffusion.eval import config as eval_config_module
from deepcompressor.app.diffusion.eval.config import DiffusionEvalConfig
from deepcompressor.app.diffusion.pipeline.config import LoRAConfig
from deepcompressor.app.diffusion.selectors import expand_selector_args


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
    @staticmethod
    def _skip_snapshot(quant):
        return {
            "wgts": tuple(quant.wgts.skips),
            "ipts": tuple(quant.ipts.skips),
            "opts": tuple(quant.opts.skips),
            "low_rank": tuple(quant.wgts.low_rank.skips) if quant.wgts.low_rank else (),
            "gptq": tuple(quant.wgts.kernel_gptq.skips) if quant.wgts.kernel_gptq else (),
            "smooth": tuple(quant.smooth.proj.skips) if quant.smooth and quant.smooth.proj else (),
            "extra": tuple(quant.extra_wgts.includes) if quant.extra_wgts else (),
        }

    @staticmethod
    def _phase0_skip_snapshot(quant):
        return {
            "wgts": list(quant.wgts.skips) if quant.wgts else [],
            "wgts_calib_range": list(quant.wgts.calib_range.skips) if quant.wgts and quant.wgts.calib_range else [],
            "gptq": list(quant.wgts.kernel_gptq.skips) if quant.wgts and quant.wgts.kernel_gptq else [],
            "low_rank": list(quant.wgts.low_rank.skips) if quant.wgts and quant.wgts.low_rank else [],
            "ipts": list(quant.ipts.skips) if quant.ipts else [],
            "ipts_calib_range": list(quant.ipts.calib_range.skips) if quant.ipts and quant.ipts.calib_range else [],
            "opts": list(quant.opts.skips) if quant.opts else [],
            "opts_calib_range": list(quant.opts.calib_range.skips) if quant.opts and quant.opts.calib_range else [],
            "smooth": list(quant.smooth.proj.skips) if quant.smooth and quant.smooth.proj else [],
            "extra_wgts": list(quant.extra_wgts.includes) if quant.extra_wgts else [],
        }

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

    def test_image_metrics_entrypoint_is_imported(self) -> None:
        self.assertTrue(callable(eval_config_module.compute_image_metrics))

    def test_single_calibration_sample_load_does_not_build_full_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as dirpath:
            cache_dir = Path(dirpath) / "caches"
            cache_dir.mkdir()
            torch.save({"value": torch.tensor([1])}, cache_dir / "0001.pt")
            torch.save({"value": torch.tensor([2])}, cache_dir / "0002.pt")
            config = DiffusionCalibCacheLoaderConfig(
                data="unit", num_samples=2, batch_size=1, path=dirpath
            )

            sample = config.load_sample()

        self.assertEqual(sample["value"].item(), 1)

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

    def test_collection_sampling_refreshes_protocol_identity(self) -> None:
        config = DiffusionEvalConfig(
            protocol="fmeuler{num_steps}-g{guidance_scale}",
            num_steps=4,
            guidance_scale=1.0,
        )

        config.update_sampling(num_steps=1, guidance_scale=2.5)

        self.assertEqual(config.protocol, "fmeuler1-g2.5")

    def test_collection_sampling_rejects_fixed_protocol(self) -> None:
        config = DiffusionEvalConfig(protocol="fmeuler4-g1.0", num_steps=4, guidance_scale=1.0)

        with self.assertRaisesRegex(ValueError, "num_steps"):
            config.update_sampling(num_steps=1)

    def test_compact_selector_requires_all_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            expand_selector_args(["--model", "flux.1-dev", "--format", "int4"])

    def test_model_format_recipe_matrix_parses_to_expected_algorithms(self) -> None:
        models = (
            "flux.1-dev",
            "qwenimage",
            "flux2-klein",
            "boogu-image-edit-turbo",
        )
        formats = ("int4", "nvfp4")
        recipes = ("w4a4-svd-gptq", "w4a4-gptq", "w4a16-gptq", "bf16")
        for model, quant_format, recipe in product(models, formats, recipes):
            with self.subTest(model=model, format=quant_format, recipe=recipe):
                args = expand_selector_args(
                    [
                        "--model",
                        model,
                        "--format",
                        quant_format,
                        "--recipe",
                        recipe,
                        "--preset",
                        "fast",
                    ]
                )
                config, _ = DiffusionPtqRunConfig.get_parser().parse_args(args)
                quant = config.quant

                self.assertEqual(quant.format, quant_format)
                self.assertEqual(quant.recipe, recipe)
                self.assertEqual(quant.preset, "fast")
                self.assertEqual(quant.calib.num_samples, 64)
                self.assertEqual(quant.enabled_wgts, recipe != "bf16")
                self.assertEqual(quant.enabled_ipts, recipe.startswith("w4a4"))
                self.assertEqual(quant.enabled_smooth, recipe.startswith("w4a4"))
                self.assertEqual(quant.wgts.enabled_low_rank, recipe == "w4a4-svd-gptq")
                self.assertEqual(quant.wgts.enabled_gptq, recipe != "bf16")
                if quant_format == "nvfp4" and recipe == "w4a16-gptq":
                    self.assertEqual(str(quant.wgts.dtype), "sfp4_e2m1_all")
                    extra_includes = quant.extra_wgts.includes if quant.extra_wgts is not None else []
                    self.assertTrue(all("norm" in key for key in extra_includes))

    def test_svd_gptq_selector_matches_phase0_baseline(self) -> None:
        baseline_path = Path(__file__).resolve().parents[1] / "reports/refactor/phase0-baseline-990f217.json"
        snapshots = json.loads(baseline_path.read_text(encoding="utf-8"))["config_snapshots"]
        models = ("flux.1-dev", "qwenimage", "flux2-klein", "boogu-image-edit-turbo")
        for model, quant_format in product(models, ("int4", "nvfp4")):
            with self.subTest(model=model, format=quant_format):
                selected, _ = DiffusionPtqRunConfig.get_parser().parse_args(
                    expand_selector_args(
                        [
                            "--model",
                            model,
                            "--format",
                            quant_format,
                            "--recipe",
                            "w4a4-svd-gptq",
                            "--preset",
                            "accurate",
                        ]
                    )
                )
                expected = snapshots[f"{model}/{quant_format}"]
                self.assertEqual(self._phase0_skip_snapshot(selected.quant), expected["skips"])
                self.assertEqual(selected.quant.generate_default_dirname(), expected["default_dirname"])
                cache_paths = dataclasses.asdict(selected.cache.path)
                # Stage files added after the baseline was taken (``rotate.pt``) are absent from
                # it; without their stage enabled they must be empty, and the rest must match.
                added = {key: value for key, value in cache_paths.items() if key not in expected["cache_paths"]}
                self.assertEqual({key: value for key, value in added.items() if value}, {})
                self.assertEqual(
                    {key: value for key, value in cache_paths.items() if key in expected["cache_paths"]},
                    expected["cache_paths"],
                )


if __name__ == "__main__":
    unittest.main()
