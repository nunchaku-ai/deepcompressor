# -*- coding: utf-8 -*-

import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.quant.smooth import smooth_diffusion_up_proj
from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache


class DiffusionSmoothTest(unittest.TestCase):
    def test_split_up_projection_uses_full_ffn_and_hooks_every_split(self) -> None:
        up_projs = (nn.Linear(4, 3), nn.Linear(4, 3))
        ffn_module = nn.Sequential(up_projs[0], nn.SiLU(), nn.Linear(3, 4))
        ffn = types.SimpleNamespace(
            name="block.ffn",
            module=ffn_module,
            parent=types.SimpleNamespace(norm_type="layer_norm"),
            up_projs=up_projs,
            up_proj=up_projs[0],
            up_proj_key="transformer_ffn_up_proj",
            up_proj_name="block.ffn.up.0",
            down_proj=nn.Linear(3, 4),
        )
        inputs = TensorsCache(TensorCache([torch.zeros(1, 4)], channels_dim=-1))
        block_cache = {ffn.up_proj_name: IOTensorsCache(inputs=inputs)}
        config = types.SimpleNamespace(
            enabled_wgts=True,
            enabled_ipts=False,
            enabled_extra_wgts=False,
            wgts=types.SimpleNamespace(is_enabled_for=lambda _: True, low_rank=None),
            ipts=object(),
            smooth=types.SimpleNamespace(
                enabled_proj=True,
                proj=types.SimpleNamespace(is_enabled_for=lambda _: True, fuse_when_possible=False),
            ),
            develop_dtype=torch.float32,
        )
        scale = torch.ones(4)

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=scale
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            cache = smooth_diffusion_up_proj(None, ffn, config, {}, block_cache)

        self.assertIs(cache[ffn.up_proj_name], scale)
        self.assertEqual(smooth.call_args.args[1], up_projs)
        self.assertIs(smooth.call_args.kwargs["eval_module"], ffn_module)
        smoother.return_value.as_hook.return_value.register.assert_called_once_with(up_projs)


if __name__ == "__main__":
    unittest.main()
