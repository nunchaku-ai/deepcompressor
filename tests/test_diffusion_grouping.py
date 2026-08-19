# -*- coding: utf-8 -*-
"""The grouping contract every calibration pass builds on."""

import types
import unittest

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.nn.grouping import (
    EvalTarget,
    iter_projection_groups,
    unite_shared_inputs,
)
from deepcompressor.app.diffusion.nn.struct import (
    DiffusionAttentionStruct,
    DiffusionFeedForwardStruct,
    DiffusionModelStruct,
)
from test_diffusion_struct_construction import BUILDERS


def _build_struct(builder, *, shift: bool = False) -> DiffusionModelStruct:
    from deepcompressor.app.diffusion.nn.patch import (
        replace_fused_linear_with_concat_linear,
        replace_up_block_conv_with_concat_conv,
        shift_input_activations,
    )

    torch.manual_seed(0)
    model = builder().eval()
    replace_fused_linear_with_concat_linear(model)
    replace_up_block_conv_with_concat_conv(model)
    if shift:
        shift_input_activations(model)
    return DiffusionModelStruct.construct(model)


def _layers(struct: DiffusionModelStruct) -> list:
    return [*struct.pre_module_structs.values(), *struct.block_structs, *struct.post_module_structs.values()]


class GroupingCompletenessTest(unittest.TestCase):
    """Every key module belongs to exactly one group, at both granularities."""

    def test_groups_partition_the_key_modules(self) -> None:
        for name, builder in BUILDERS.items():
            for shift in (False, True):
                with self.subTest(model=f"{name}+shift" if shift else name):
                    struct = _build_struct(builder, shift=shift)
                    expected = [module_name for _, module_name, *_ in struct.named_key_modules()]
                    for united in (False, True):
                        seen = []
                        for layer in _layers(struct):
                            groups = iter_projection_groups(layer)
                            if united:
                                groups = unite_shared_inputs(groups)
                            for group in groups:
                                seen.extend(group.module_names)
                        self.assertEqual(sorted(seen), sorted(expected))
                        self.assertEqual(len(seen), len(set(seen)))

    def test_a_group_is_named_after_a_member_and_reads_one_cache(self) -> None:
        for name, builder in BUILDERS.items():
            with self.subTest(model=name):
                struct = _build_struct(builder)
                for layer in _layers(struct):
                    for group in iter_projection_groups(layer):
                        self.assertEqual(group.name, group.module_names[group.anchor])
                        # The cache owner is a member of some group reading the same tensor.
                        self.assertEqual(len(group.member_keys), len(group.modules))
                        self.assertIn(group.channels_dim, (-1, 1))

    def test_members_that_share_an_input_share_a_cache_entry(self) -> None:
        for name, builder in BUILDERS.items():
            with self.subTest(model=name):
                struct = _build_struct(builder)
                for layer in _layers(struct):
                    owners = {}
                    for group in iter_projection_groups(layer):
                        owners.setdefault(group.input_id, group.input_cache_name)
                        self.assertEqual(owners[group.input_id], group.input_cache_name)


class AttentionGroupingTest(unittest.TestCase):
    def test_self_attention_groups_qkv_and_keeps_the_output_apart(self) -> None:
        struct = _build_struct(BUILDERS["sana"])
        block = struct.block_structs[0]
        groups = {group.name.split("blocks.0.")[-1]: group for group in iter_projection_groups(block)}
        self.assertEqual(
            [name.split("blocks.0.")[-1] for name in groups["attn1.to_q"].module_names],
            ["attn1.to_q", "attn1.to_k", "attn1.to_v"],
        )
        self.assertEqual(len(groups["attn1.to_out.0"]), 1)

    def test_cross_attention_separates_the_query_from_the_encoder_projections(self) -> None:
        struct = _build_struct(BUILDERS["sana"])
        block = struct.block_structs[0]
        groups = {group.name.split("blocks.0.")[-1]: group for group in iter_projection_groups(block)}
        self.assertEqual([name.split("blocks.0.")[-1] for name in groups["attn2.to_q"].module_names], ["attn2.to_q"])
        self.assertEqual(
            [name.split("blocks.0.")[-1] for name in groups["attn2.to_k"].module_names],
            ["attn2.to_k", "attn2.to_v"],
        )

    def test_joint_attention_keeps_the_two_streams_apart(self) -> None:
        struct = _build_struct(BUILDERS["sd3"])
        block = struct.block_structs[0]
        groups = {group.name.split("blocks.0.")[-1]: group for group in iter_projection_groups(block)}
        self.assertEqual(
            [name.split("blocks.0.")[-1] for name in groups["attn.to_q"].module_names],
            ["attn.to_q", "attn.to_k", "attn.to_v"],
        )
        # The additional stream is anchored at its key projection, as its caches always were,
        # while the members keep the order the model enumerates them in.
        self.assertEqual(
            [name.split("blocks.0.")[-1] for name in groups["attn.add_k_proj"].module_names],
            ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"],
        )
        self.assertEqual(groups["attn.add_k_proj"].anchor, 1)
        # It is compared against the attention's second output.
        self.assertTrue(callable(groups["attn.add_k_proj"].eval_module))

    def test_split_kv_attention_puts_the_query_in_its_own_group(self) -> None:
        struct = _build_struct(BUILDERS["wan"])
        block = struct.block_structs[0]
        groups = [group for group in iter_projection_groups(block) if ".attn2." in group.name]
        names = [[name.split("blocks.0.")[-1] for name in group.module_names] for group in groups]
        self.assertIn(["attn2.to_q"], names)
        self.assertIn(["attn2.to_k", "attn2.to_v"], names)

    def test_a_parallel_block_feeds_attention_and_feed_forward_from_one_group(self) -> None:
        for model, projections in (
            ("flux", ["attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"]),
            (
                "flux2",
                [
                    "attn.to_qkv_mlp_proj.linears.0",
                    "attn.to_qkv_mlp_proj.linears.1",
                    "attn.to_qkv_mlp_proj.linears.2",
                    "attn.to_qkv_mlp_proj.linears.3",
                ],
            ),
        ):
            with self.subTest(model=model):
                struct = _build_struct(BUILDERS[model])
                block = struct.single_transformer_block_structs[0]
                child = iter_projection_groups(block)
                united = unite_shared_inputs(child)
                merged = next(group for group in united if len(group) == len(projections))
                self.assertEqual([name.split("blocks.0.")[-1] for name in merged.module_names], projections)
                # The attention and the feed-forward keep their own keys, and their weights stay
                # in separate groups so the low-rank branch is not fitted across both.
                self.assertEqual(len(merged.keys), 2)
                self.assertEqual(merged.eval_module, block.module)
                sharing = [group for group in child if group.input_id == merged.input_id]
                self.assertEqual(len(sharing), 2)
                self.assertTrue(all(group.input_cache_name == merged.name for group in sharing))


class FeedForwardGroupingTest(unittest.TestCase):
    def _stub(self, num_experts: int, num_up: int) -> DiffusionFeedForwardStruct:
        ffn = object.__new__(DiffusionFeedForwardStruct)
        ffn.up_proj_names = [f"block.ff.up.{index}" for index in range(num_up)]
        ffn.down_proj_names = [f"block.ff.down.{index}" for index in range(num_experts)]
        ffn.up_projs = [nn.Linear(2, 2) for _ in range(num_up)]
        ffn.config = types.SimpleNamespace(num_experts=num_experts)
        ffn.module = nn.Identity()
        ffn.name = "block.ff"
        return ffn

    def test_the_splits_of_a_fused_projection_share_one_input(self) -> None:
        ffn = self._stub(num_experts=1, num_up=4)
        ids = {ffn.input_group_id(name, "up_proj") for name in ffn.up_proj_names}
        self.assertEqual(len(ids), 1)

    def test_each_expert_reads_its_own_input(self) -> None:
        ffn = self._stub(num_experts=2, num_up=4)
        ids = [ffn.input_group_id(name, "up_proj") for name in ffn.up_proj_names]
        self.assertEqual(ids[0], ids[2])
        self.assertEqual(ids[1], ids[3])
        self.assertNotEqual(ids[0], ids[1])

    def test_a_split_projection_is_evaluated_through_the_whole_feed_forward(self) -> None:
        ffn = self._stub(num_experts=1, num_up=4)
        plan = ffn.eval_target(ffn.up_projs[0], ffn.up_proj_names[0], "up_proj", {})
        self.assertIs(plan.module, ffn.module)
        self.assertEqual(plan.name, ffn.name)
        self.assertIs(plan.scope, ffn)

    def test_the_whole_feed_forward_replays_from_the_shared_input(self) -> None:
        """Nothing can cache a feed-forward container, and it re-reads what its splits read."""
        ffn = self._stub(num_experts=1, num_up=4)
        plan = ffn.eval_target(ffn.up_projs[0], ffn.up_proj_names[0], "up_proj", {})
        self.assertTrue(plan.reads_group_input)
        target = EvalTarget.resolve(
            plan, group_input_cache_name=ffn.up_proj_names[0], member_names=ffn.up_proj_names
        )
        self.assertEqual(target.cache_name, ffn.up_proj_names[0])

    def test_an_unknown_field_is_rejected(self) -> None:
        ffn = self._stub(num_experts=1, num_up=1)
        with self.assertRaises(RuntimeError):
            ffn.input_group_id("block.ff.gate", "moe_gate")


class ProcessorOwnedGroupingTest(unittest.TestCase):
    """Projections held by the attention processor cannot be reached by running the attention."""

    class _ProcessorOwnedAttention(DiffusionAttentionStruct):
        processor_owned_projections = True

    def test_each_projection_is_evaluated_standalone(self) -> None:
        attn = object.__new__(self._ProcessorOwnedAttention)
        module = nn.Linear(4, 4)
        for field_name in ("q_proj", "k_proj", "v_proj"):
            plan = attn.eval_target(module, "block.attn.to_q", field_name, {})
            self.assertIs(plan.module, module)
            self.assertEqual(plan.name, "block.attn.to_q")
            self.assertIsNone(plan.kwargs)
            self.assertIsNone(plan.scope)

    def test_the_projections_still_share_their_input(self) -> None:
        attn = object.__new__(self._ProcessorOwnedAttention)
        attn.add_k_proj = None
        ids = {attn.input_group_id(f"block.attn.{name}", name) for name in ("q_proj", "k_proj", "v_proj")}
        self.assertEqual(len(ids), 1)

    def test_an_unknown_field_is_rejected(self) -> None:
        attn = object.__new__(self._ProcessorOwnedAttention)
        with self.assertRaises(RuntimeError):
            attn.input_group_id("block.attn.gate", "gate_proj")


if __name__ == "__main__":
    unittest.main()
