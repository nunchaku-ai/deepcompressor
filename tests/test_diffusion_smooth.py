# -*- coding: utf-8 -*-
"""What a smoothing scale covers, where it goes, and who answers with it."""

import types
import typing as tp
import unittest
from unittest import mock

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.nn.grouping import EvalTarget, ProjectionGroup
from deepcompressor.app.diffusion.quant.smooth import (
    SmoothTask,
    plan_diffusion_smoothing,
    smooth_diffusion_task,
)
from deepcompressor.data.cache import IOTensorsCache, TensorCache, TensorsCache
from test_diffusion_grouping import _build_struct
from test_diffusion_struct_construction import BUILDERS


def _make_config(*, fuse: bool = False, skips: tp.Container[str] = ()) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        enabled_wgts=True,
        enabled_ipts=False,
        enabled_extra_wgts=False,
        wgts=types.SimpleNamespace(is_enabled_for=lambda key: key not in skips, low_rank=None, enabled_low_rank=False),
        ipts=object(),
        unsigned_ipts=object(),
        smooth=types.SimpleNamespace(
            enabled_proj=True,
            proj=types.SimpleNamespace(is_enabled_for=lambda _: True, fuse_when_possible=fuse),
        ),
        develop_dtype=torch.float32,
    )


def _group(
    modules: dict[str, nn.Module],
    *,
    key: str = "transformer_out_proj",
    field: str = "o_proj",
    spans: tuple[int, ...] | None = None,
) -> ProjectionGroup:
    names = tuple(modules)
    members = tuple(modules.values())
    return ProjectionGroup(
        name=names[0],
        modules=members,
        module_names=names,
        member_keys=(key,) * len(members),
        field_names=(field,) * len(members),
        member_evals=tuple(EvalTarget(module, name, names[0], None) for name, module in modules.items()),
        input_id=names[0],
        input_cache_name=names[0],
        channels_dim=-1,
        spans=spans or (len(members),),
    )


def _cache(*names: str) -> dict[str, IOTensorsCache]:
    return {name: IOTensorsCache(inputs=TensorsCache(TensorCache([torch.zeros(1, 4)]))) for name in names}


class SmoothTaskTest(unittest.TestCase):
    """One task is one scale."""

    def _run(self, task: SmoothTask, config, *, scale: torch.Tensor | None = None):
        scale = torch.ones(4) if scale is None else scale
        names = [name for group in task.groups for name in group.module_names]
        with (
            mock.patch("deepcompressor.app.diffusion.quant.smooth.Quantizer"),
            mock.patch(
                "deepcompressor.app.diffusion.quant.smooth.smooth_linear_modules", return_value=scale
            ) as smooth,
            mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother,
        ):
            cache = smooth_diffusion_task(task, config, {}, _cache(*names))
        return cache, smooth, smoother.return_value.as_hook.return_value.register

    def test_a_group_that_cannot_divide_its_scale_out_hooks_it_onto_its_modules(self) -> None:
        modules = {"block.ffn.up.0": nn.Linear(4, 3), "block.ffn.up.1": nn.Linear(4, 3)}
        task = SmoothTask(groups=[_group(modules, key="transformer_ffn_up_proj", field="up_proj")])
        scale = torch.full((4,), 2.0)

        cache, smooth, register = self._run(task, _make_config(), scale=scale)

        self.assertIs(cache["block.ffn.up.0"], scale)
        self.assertIsNone(smooth.call_args.args[0])
        self.assertEqual(smooth.call_args.args[1], list(modules.values()))
        register.assert_called_once_with(list(modules.values()))
        for module in modules.values():
            self.assertEqual(module.in_smooth_cache_key, "block.ffn.up.0")

    def test_a_divided_out_scale_is_recorded_against_the_absorber_and_needs_no_hook(self) -> None:
        norm = nn.LayerNorm(4)
        group = _group({"block.attn.to_q": nn.Linear(4, 4)}, key="transformer_qkv_proj", field="q_proj")
        task = SmoothTask(groups=[group], absorbers=[norm])

        _, smooth, register = self._run(task, _make_config(fuse=True))

        self.assertEqual(smooth.call_args.args[0], [norm])
        self.assertEqual(norm.out_smooth_cache_key, "block.attn.to_q")
        register.assert_not_called()

    def test_groups_sharing_a_scale_each_record_it_under_their_own_name(self) -> None:
        out = _group({"block.attn.to_out.0": nn.Linear(4, 4)})
        add_out = _group({"block.attn.to_add_out": nn.Linear(4, 4)}, key="transformer_add_out_proj")
        v_proj = nn.Linear(4, 4)
        task = SmoothTask(groups=[out, add_out], absorbers=[v_proj])
        scale = torch.full((4,), 3.0)

        cache, smooth, _ = self._run(task, _make_config(fuse=True), scale=scale)

        self.assertEqual(smooth.call_args.args[1], [out.module, add_out.module])
        self.assertIs(cache["block.attn.to_out.0"], scale)
        self.assertIs(cache["block.attn.to_add_out"], scale)
        self.assertEqual(add_out.module.in_smooth_cache_key, "block.attn.to_add_out")
        # The scale lives on the module the search divided it out of, once for the whole task.
        self.assertEqual(v_proj.out_smooth_cache_key, "block.attn.to_out.0")

    def test_a_group_that_is_not_smoothed_still_answers_with_a_shared_scale(self) -> None:
        out = _group({"block.attn.to_out.0": nn.Linear(4, 4)})
        add_out = _group({"block.attn.to_add_out": nn.Linear(4, 4)}, key="transformer_add_out_proj")
        task = SmoothTask(groups=[out, add_out], absorbers=[nn.Linear(4, 4)])

        cache, smooth, _ = self._run(task, _make_config(fuse=True, skips={"transformer_add_out_proj"}))

        self.assertEqual(smooth.call_args.args[1], [out.module])
        self.assertEqual(smooth.call_args.kwargs["extra_modules"], [add_out.module])
        self.assertIn("block.attn.to_add_out", cache)

    def test_a_task_nobody_asks_to_smooth_does_nothing(self) -> None:
        group = _group({"block.attn.to_out.0": nn.Linear(4, 4)})

        cache, smooth, register = self._run(SmoothTask(groups=[group]), _make_config(skips={"transformer_out_proj"}))

        self.assertEqual(cache, {})
        smooth.assert_not_called()
        register.assert_not_called()

    def test_a_shared_transform_stops_at_the_boundaries_of_the_united_groups(self) -> None:
        # A group of three that was united with a group of one: the search may fit one low-rank
        # branch across the three, but not across the boundary.
        qkv_up = _group(
            {f"block.attn.to_{name}": nn.Linear(4, 4) for name in ("q", "k", "v")} | {"block.ffn.up": nn.Linear(4, 4)},
            key="transformer_qkv_proj",
            field="q_proj",
            spans=(3, 1),
        )
        _, smooth, _ = self._run(SmoothTask(groups=[qkv_up]), _make_config())
        self.assertEqual(smooth.call_args.kwargs["splits"], [3])

        out = _group({"block.attn.to_out.0": nn.Linear(4, 4)})
        add_out = _group({"block.attn.to_add_out": nn.Linear(4, 4)}, key="transformer_add_out_proj")
        task = SmoothTask(groups=[out, add_out], absorbers=[nn.Linear(4, 4)])
        _, smooth, _ = self._run(task, _make_config(fuse=True))
        self.assertEqual(smooth.call_args.kwargs["splits"], [1])


class SmoothPlanTest(unittest.TestCase):
    """The plan follows the model's topology, which the structs answer for."""

    def _plan(self, model: str, *, fuse: bool) -> list[SmoothTask]:
        struct = _build_struct(BUILDERS[model])
        return plan_diffusion_smoothing(struct.block_structs[0], _make_config(fuse=fuse))

    def test_a_scale_covers_one_input_unless_it_is_divided_into_shared_values(self) -> None:
        for model in ("flux", "sd3", "flux2", "qwenimage"):
            with self.subTest(model=model):
                # Attention mixes the streams, so one scale in the values serves both outputs.
                shared = [task.groups for task in self._plan(model, fuse=True) if len(task.groups) > 1]
                self.assertEqual(len(shared), 1)
                self.assertEqual(
                    [group.field_name for group in shared[0]],
                    ["o_proj", "add_o_proj"],
                )
                # Without that shared home, each output projection keeps a scale of its own.
                for task in self._plan(model, fuse=False):
                    self.assertEqual(len(task.groups), 1)
                    self.assertEqual(task.absorbers, [])

    def test_a_cross_attention_divides_its_scale_into_the_encoder_side_values(self) -> None:
        struct = _build_struct(BUILDERS["pixart"])
        attn = struct.block_structs[0].attn_structs[1]

        self.assertIsNone(attn.v_proj)
        # The values of a cross attention come from the encoder, so they hang off the added stream.
        self.assertEqual(attn.scale_absorbers("o_proj"), [attn.add_v_proj])

    def test_linear_attention_keeps_its_scale_out_of_the_values(self) -> None:
        struct = _build_struct(BUILDERS["sana"])
        attn = struct.block_structs[0].attn_structs[0]

        self.assertTrue(attn.config.linear_attn)
        self.assertEqual(attn.scale_absorbers("o_proj"), [])

    def test_a_modulated_norm_is_not_asked_to_hold_a_scale(self) -> None:
        block = _build_struct(BUILDERS["sd3"]).block_structs[0]
        self.assertTrue(block.norm_type.startswith("ada_norm"))
        self.assertEqual(block.attn_structs[0].scale_absorbers("q_proj"), [])
        self.assertEqual(block.ffn_struct.scale_absorbers("up_proj"), [])

        # A plain norm applies its weight after normalizing, which a scale can be folded into.
        block = _build_struct(BUILDERS["qwenimage"]).block_structs[0]
        self.assertEqual(block.norm_type, "layer_norm")
        self.assertEqual(block.attn_structs[0].scale_absorbers("q_proj"), [block.pre_attn_norms[0]])
        self.assertEqual(block.ffn_struct.scale_absorbers("up_proj"), [block.pre_ffn_norm])

    def test_a_norm_without_an_affine_weight_holds_no_scale(self) -> None:
        block = _build_struct(BUILDERS["qwenimage"]).block_structs[0]
        norm = block.pre_attn_norms[0]
        self.assertIsNone(norm.weight)

        divided = [task.absorbers for task in plan_diffusion_smoothing(block, _make_config(fuse=True))]
        self.assertNotIn([norm], divided)

    def test_every_key_module_is_planned_exactly_once(self) -> None:
        for model, builder in BUILDERS.items():
            for fuse in (False, True):
                with self.subTest(model=model, fuse=fuse):
                    struct = _build_struct(builder)
                    for layer in struct.block_structs:
                        planned = [
                            name
                            for task in plan_diffusion_smoothing(layer, _make_config(fuse=fuse))
                            for group in task.groups
                            for name in group.module_names
                        ]
                        expected = [name for _, name, *_ in layer.named_key_modules()]
                        self.assertEqual(sorted(planned), sorted(expected))
                        self.assertEqual(len(planned), len(set(planned)))


if __name__ == "__main__":
    unittest.main()
