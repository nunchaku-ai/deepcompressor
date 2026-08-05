# -*- coding: utf-8 -*-

import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.quant.smooth import (
    smooth_diffusion_out_proj,
    smooth_diffusion_up_proj,
)
from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache


def _make_config(*, fuse: bool = False) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        enabled_wgts=True,
        enabled_ipts=False,
        enabled_extra_wgts=False,
        wgts=types.SimpleNamespace(is_enabled_for=lambda _: True, low_rank=None, enabled_low_rank=False),
        ipts=object(),
        smooth=types.SimpleNamespace(
            enabled_proj=True,
            proj=types.SimpleNamespace(is_enabled_for=lambda _: True, fuse_when_possible=fuse),
        ),
        develop_dtype=torch.float32,
    )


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
        config = _make_config()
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

    def test_a_norm_without_an_affine_weight_is_not_fused_into(self) -> None:
        up_proj = nn.Linear(4, 3)
        ffn = types.SimpleNamespace(
            name="block.ffn",
            module=nn.Sequential(up_proj, nn.SiLU(), nn.Linear(3, 4)),
            parent=types.SimpleNamespace(norm_type="layer_norm"),
            up_projs=(up_proj,),
            up_proj=up_proj,
            up_proj_key="transformer_ffn_up_proj",
            up_proj_name="block.ffn.up",
            down_proj=nn.Linear(3, 4),
        )
        # Blocks that take their scale and shift from a modulation layer normalize without one.
        pre_ffn_norm = nn.LayerNorm(4, elementwise_affine=False)
        block_cache = {ffn.up_proj_name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.zeros(1, 4)])))}

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=torch.ones(4)
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            smooth_diffusion_up_proj(pre_ffn_norm, ffn, _make_config(fuse=True), {}, block_cache)

        self.assertIsNone(smooth.call_args.args[0])
        smoother.return_value.as_hook.return_value.register.assert_called_once_with(ffn.up_projs)

    def test_joint_attention_without_an_additional_output_projection_smooths_only_its_own(self) -> None:
        o_proj = nn.Linear(4, 4)
        attn = types.SimpleNamespace(
            name="block.attn",
            o_proj=o_proj,
            o_proj_name="block.attn.to_out.0",
            # The last block of a joint model produces no additional stream to project.
            add_o_proj=None,
            add_o_proj_name="block.attn.to_add_out",
            v_proj=nn.Linear(4, 4),
            add_v_proj=nn.Linear(4, 4),
            out_proj_key="transformer_out_proj",
            add_out_proj_key="transformer_add_out_proj",
            is_joint_attn=lambda: True,
            processor_owned_projections=False,
            config=types.SimpleNamespace(linear_attn=False),
        )
        block_cache = {attn.o_proj_name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.zeros(1, 4)])))}

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=torch.ones(4)
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            cache = smooth_diffusion_out_proj(attn, _make_config(), {}, block_cache)

        self.assertEqual(list(cache), [attn.o_proj_name])
        smooth.assert_called_once()
        self.assertIs(smooth.call_args.args[1], o_proj)
        smoother.return_value.as_hook.return_value.register.assert_called_once_with(o_proj)

    def test_joint_attention_scales_each_output_projection_on_its_own(self) -> None:
        attn = _joint_attn()
        block_cache = {
            attn.o_proj_name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.zeros(1, 4)]))),
            attn.add_o_proj_name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.ones(1, 4)]))),
        }
        scales = [torch.ones(4), torch.full((4,), 2.0)]

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", side_effect=scales
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            cache = smooth_diffusion_out_proj(attn, _make_config(), {}, block_cache)

        self.assertIs(cache[attn.o_proj_name], scales[0])
        self.assertIs(cache[attn.add_o_proj_name], scales[1])
        self.assertEqual(attn.o_proj.in_smooth_cache_key, attn.o_proj_name)
        self.assertEqual(attn.add_o_proj.in_smooth_cache_key, attn.add_o_proj_name)
        # Each stream shapes its scale from its own inputs alone, so neither carries the other.
        for call, module in zip(smooth.call_args_list, (attn.o_proj, attn.add_o_proj), strict=True):
            self.assertIs(call.args[1], module)
            self.assertIsNone(call.args[0])
        self.assertEqual(
            smoother.return_value.as_hook.return_value.register.call_args_list,
            [mock.call(attn.o_proj), mock.call(attn.add_o_proj)],
        )
        for v_proj in (attn.v_proj, attn.add_v_proj):
            self.assertFalse(hasattr(v_proj, "out_smooth_cache_key"))

    def test_fused_joint_attention_records_the_shared_scale_under_both_names(self) -> None:
        attn = _joint_attn()
        block_cache = {
            name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.zeros(1, 4)])))
            for name in (attn.name, attn.o_proj_name, attn.add_o_proj_name)
        }
        scale = torch.full((4,), 3.0)

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch("deepcompressor.app.diffusion.quant.smooth.wrap_joint_attn"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=scale
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            cache = smooth_diffusion_out_proj(attn, _make_config(fuse=True), {}, block_cache, {})

        smooth.assert_called_once()
        self.assertEqual(smooth.call_args.args[0], [attn.v_proj, attn.add_v_proj])
        self.assertEqual(smooth.call_args.args[1], [attn.o_proj, attn.add_o_proj])
        # Both streams read the values the scale was divided out of, so both answer with it.
        self.assertIs(cache[attn.o_proj_name], scale)
        self.assertIs(cache[attn.add_o_proj_name], scale)
        for v_proj in (attn.v_proj, attn.add_v_proj):
            self.assertEqual(v_proj.out_smooth_cache_key, attn.o_proj_name)
        smoother.return_value.as_hook.return_value.register.assert_not_called()

    def test_cross_attention_folds_its_scale_into_the_encoder_side_value_projection(self) -> None:
        # A cross attention takes its values from the encoder, so they hang off the added stream.
        attn = _joint_attn(joint=False, v_proj=None, add_o_proj=None)
        block_cache = {attn.o_proj_name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.zeros(1, 4)])))}

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=torch.ones(4)
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            smooth_diffusion_out_proj(attn, _make_config(fuse=True), {}, block_cache)

        self.assertEqual(smooth.call_args.args[0], [attn.add_v_proj])
        self.assertEqual(attn.add_v_proj.out_smooth_cache_key, attn.o_proj_name)
        smoother.return_value.as_hook.return_value.register.assert_not_called()

    def test_a_value_projection_that_also_makes_queries_and_keys_is_not_fused_into(self) -> None:
        # A fused qkv projection's rows do not line up with the output projection's channels.
        attn = _joint_attn(joint=False, v_proj=nn.Linear(4, 12), add_v_proj=None, add_o_proj=None)

        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=torch.ones(4)
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            smooth_diffusion_out_proj(attn, _make_config(fuse=True), {}, None)

        self.assertIsNone(smooth.call_args.args[0])
        smoother.return_value.as_hook.return_value.register.assert_called_once_with(attn.o_proj)


def _joint_attn(*, joint: bool = True, **overrides) -> types.SimpleNamespace:
    fields = dict(
        name="block.attn",
        o_proj=nn.Linear(4, 4),
        o_proj_name="block.attn.to_out.0",
        add_o_proj=nn.Linear(4, 4),
        add_o_proj_name="block.attn.to_add_out",
        v_proj=nn.Linear(4, 4),
        add_v_proj=nn.Linear(4, 4),
        out_proj_key="transformer_out_proj",
        add_out_proj_key="transformer_add_out_proj",
        is_joint_attn=lambda: joint,
        filter_kwargs=lambda kwargs: kwargs,
        processor_owned_projections=False,
        config=types.SimpleNamespace(linear_attn=False),
    )
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


if __name__ == "__main__":
    unittest.main()
