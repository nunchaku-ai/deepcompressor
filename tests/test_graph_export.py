# -*- coding: utf-8 -*-

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepcompressor.graph.annotate import merge_annotations, transform_effect, transform_provenance
from deepcompressor.graph.export import _fold, block_scopes, leaf_module_paths, trace_to_onnx
from deepcompressor.graph.probe import probe_module
from deepcompressor.graph.spec import GraphTransform, GraphTransformSpec, SkippedTransform
from deepcompressor.graph.transform import apply_graph_transforms, prune_graph_transform_sources


class _Attention(nn.Module):
    _deepcompressor_qkv_dispatch = "target_presence"

    def __init__(self) -> None:
        super().__init__()
        self.to_q = nn.Linear(4, 4)
        self.to_k = nn.Linear(4, 2)
        self.to_v = nn.Linear(4, 2)
        self.to_out = nn.Linear(8, 4)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "to_qkv"):
            query, key, value = self.to_qkv.split_outputs(self.to_qkv(inputs))
        else:
            query, key, value = self.to_q(inputs), self.to_k(inputs), self.to_v(inputs)
        return self.to_out(torch.cat((query, key, value), dim=-1))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.attn = _Attention()
        self.proj_in = nn.Linear(4, 6)
        self.proj_out = nn.Linear(6, 4)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs + self.attn(self.norm(inputs))
        return hidden + self.proj_out(F.silu(self.proj_in(hidden))).contiguous()


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            inputs = block(inputs)
        return inputs


def _spec() -> GraphTransformSpec:
    transforms = []
    for index in (0, 1):
        transforms.append(
            GraphTransform(
                kind="fuse_qkv",
                target=f"blocks.{index}.attn.to_qkv",
                sources=(
                    f"blocks.{index}.attn.to_q",
                    f"blocks.{index}.attn.to_k",
                    f"blocks.{index}.attn.to_v",
                ),
                parameters={"dispatch": "target_presence", "remove_sources": True},
            )
        )
        transforms.append(
            GraphTransform(
                kind="split_output",
                target=f"blocks.{index}.proj_in",
                sources=(f"blocks.{index}.proj_in",),
                parameters={"widths": [2, 4]},
            )
        )
        transforms.append(
            GraphTransform(
                kind="split_input",
                target=f"blocks.{index}.attn.to_out",
                sources=(f"blocks.{index}.attn.to_out",),
                parameters={"widths": [4, 4]},
            )
        )
    return GraphTransformSpec(
        model="probe",
        graph_fingerprint="",
        transforms=tuple(transforms),
        skipped=(SkippedTransform(kind="fuse_swiglu", sources=("blocks.0.proj_out",), reason="no gate"),),
    )


class TestTransformProvenance(unittest.TestCase):
    def test_fusion_is_recorded_on_both_sides(self) -> None:
        provenance = transform_provenance(_spec())
        target = provenance["blocks.0.attn.to_qkv"]
        self.assertEqual(target["transform"], "fuse_qkv")
        self.assertEqual(
            target["fused_from"],
            ["blocks.0.attn.to_q", "blocks.0.attn.to_k", "blocks.0.attn.to_v"],
        )
        for source in target["fused_from"]:
            self.assertEqual(provenance[source]["fused_into"], "blocks.0.attn.to_qkv")

    def test_a_replacement_names_the_module_it_came_out_of(self) -> None:
        provenance = transform_provenance(_spec())
        # The widths decide how many sub-Linears the replacement builds, so the paths are known
        # from the spec alone, without touching the model.
        for index in (0, 1):
            self.assertEqual(provenance[f"blocks.0.proj_in.linears.{index}"]["carved_from"], "blocks.0.proj_in")
        self.assertNotIn("blocks.0.proj_in.linears.2", provenance)
        self.assertEqual(
            provenance["blocks.0.proj_in"]["replaced_by"],
            [
                "blocks.0.proj_in.linears.0",
                "blocks.0.proj_in.linears.1",
            ],
        )

    def test_the_two_split_kinds_do_not_claim_the_same_effect(self) -> None:
        spec = _spec()
        by_kind = {transform.kind: transform_effect(transform) for transform in spec.transforms}
        self.assertIn("one smoothing scale serves them all", by_kind["split_output"])
        self.assertIn("a scale of its own", by_kind["split_input"])

    def test_a_swiglu_fusion_lands_on_a_path_that_was_also_a_source(self) -> None:
        # `FusedSwiGLUFeedForward` holds the concatenated projection at its own `linear_1`, which for
        # a Lumina-style block is the name of one of the projections it absorbed. That one survives
        # as the absorber and must not also be told it was absorbed.
        spec = GraphTransformSpec(
            model="lumina",
            graph_fingerprint="",
            transforms=(
                GraphTransform(
                    kind="fuse_swiglu",
                    target="blocks.0.feed_forward",
                    sources=("blocks.0.feed_forward.linear_1", "blocks.0.feed_forward.linear_3"),
                ),
            ),
        )
        provenance = transform_provenance(spec)
        absorber = provenance["blocks.0.feed_forward.linear_1"]
        self.assertEqual(
            absorber["fused_from"],
            ["blocks.0.feed_forward.linear_1", "blocks.0.feed_forward.linear_3"],
        )
        self.assertNotIn("fused_into", absorber)
        # The one that really does disappear points at the weight, not at the wrapping module.
        gone = provenance["blocks.0.feed_forward.linear_3"]
        self.assertEqual(gone["fused_into"], "blocks.0.feed_forward.linear_1")
        self.assertEqual(provenance["blocks.0.feed_forward"]["replaced_by"], ["blocks.0.feed_forward.linear_1"])

    def test_a_qkv_fusion_still_lands_on_its_own_target(self) -> None:
        provenance = transform_provenance(_spec())
        self.assertNotIn("replaced_by", provenance["blocks.0.attn.to_qkv"])
        self.assertEqual(provenance["blocks.0.attn.to_q"]["fused_into"], "blocks.0.attn.to_qkv")

    def test_a_skipped_transform_keeps_its_reason(self) -> None:
        provenance = transform_provenance(_spec())
        self.assertEqual(provenance["blocks.0.proj_out"]["transform_skip_reason"], "no gate")


class TestFold(unittest.TestCase):
    def test_a_note_naming_its_block_is_folded_with_the_path(self) -> None:
        # Otherwise every block keeps a row of its own, each showing a `*` that claims to stand for
        # all of them — five rows all saying "and the other four".
        paths = [f"blocks.{index}.attn.to_q" for index in range(5)]
        notes = {path: f"fused into `blocks.{index}.attn.to_qkv`" for index, path in enumerate(paths)}
        self.assertEqual(
            _fold(paths, notes),
            ["- `blocks.*.attn.to_q` ×5 — fused into `blocks.*.attn.to_qkv`"],
        )

    def test_a_lone_path_carries_no_count(self) -> None:
        self.assertEqual(_fold(["proj_out"], {}), ["- `proj_out`"])

    def test_paths_that_differ_beyond_the_block_index_stay_apart(self) -> None:
        rows = _fold(["blocks.0.attn.to_q", "blocks.0.attn.to_k"], {})
        self.assertEqual(len(rows), 2)


class TestTraceToOnnx(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.inputs = torch.randn(2, 4)
        self.model = _Model().eval()
        self.before = probe_module(self.model, self.inputs)
        self.spec = _spec()
        apply_graph_transforms(self.model, self.spec)
        prune_graph_transform_sources(self.model, self.spec)
        self.after = probe_module(self.model, self.inputs)

    def test_only_leaves_become_nodes(self) -> None:
        leaves = leaf_module_paths(self.before.modules)
        self.assertIn("blocks.0.attn.to_q", leaves)
        # A container's computation is drawn by its children, so it is not a node of its own.
        self.assertNotIn("blocks.0.attn", leaves)
        self.assertNotIn("blocks.0", leaves)

    def test_repeated_blocks_are_grouped_into_a_family(self) -> None:
        self.assertEqual(block_scopes(self.after.modules), {"blocks": [0, 1]})

    def test_every_edge_has_a_producer_or_is_a_graph_input(self) -> None:
        # Dropping a no-op is the one place the writer can silently disconnect the graph, so the
        # invariant is asserted rather than eyeballed: nothing may reference a tensor that neither
        # a node produces nor the graph declares as an input.
        for stage, trace in (("before", self.before), ("after", self.after)):
            model = trace_to_onnx(trace, name=stage)
            produced = {name for node in model.graph.node for name in node.output}
            declared = {value.name for value in model.graph.input}
            for node in model.graph.node:
                for name in node.input:
                    with self.subTest(stage=stage, node=node.name, tensor=name):
                        self.assertTrue(name in produced or name in declared)

    def test_a_scope_restricts_the_graph_to_one_block(self) -> None:
        whole = trace_to_onnx(self.after, name="whole")
        one = trace_to_onnx(self.after, scope="blocks.1", name="one")
        self.assertLess(len(one.graph.node), len(whole.graph.node))
        for node in one.graph.node:
            self.assertTrue(node.name.startswith("blocks.1"))

    def test_annotations_reach_the_nodes_that_carry_them(self) -> None:
        provenance = transform_provenance(self.spec)
        annotations = merge_annotations(
            provenance, {"blocks.0.attn.to_qkv": {"tier": "w4a4", "techniques": ["weights", "smooth"]}}
        )
        model = trace_to_onnx(self.after, annotations=annotations, name="after")
        nodes = {node.name: node for node in model.graph.node}
        attributes = {attribute.name: attribute for attribute in nodes["blocks.0.attn.to_qkv"].attribute}
        self.assertEqual(attributes["tier"].s, b"w4a4")
        # A list becomes a STRINGS attribute, which a viewer shows one member per row rather than
        # as a Python repr.
        self.assertEqual([item.decode() for item in attributes["techniques"].strings], ["weights", "smooth"])
        self.assertEqual(
            [item.decode() for item in attributes["fused_from"].strings],
            ["blocks.0.attn.to_q", "blocks.0.attn.to_k", "blocks.0.attn.to_v"],
        )

    def test_an_empty_annotation_list_is_not_emitted(self) -> None:
        # `make_node` cannot infer an attribute type from an empty list; a bf16 module has no
        # techniques, and that must not be a crash.
        model = trace_to_onnx(self.after, annotations={"blocks.0.attn.to_qkv": {"techniques": []}}, name="after")
        nodes = {node.name: node for node in model.graph.node}
        self.assertNotIn("techniques", {a.name for a in nodes["blocks.0.attn.to_qkv"].attribute})

    def test_the_fused_target_replaces_its_sources_in_the_after_graph(self) -> None:
        before_nodes = {node.name for node in trace_to_onnx(self.before, name="before").graph.node}
        after_nodes = {node.name for node in trace_to_onnx(self.after, name="after").graph.node}
        self.assertIn("blocks.0.attn.to_q", before_nodes)
        self.assertNotIn("blocks.0.attn.to_qkv", before_nodes)
        self.assertIn("blocks.0.attn.to_qkv", after_nodes)
        self.assertNotIn("blocks.0.attn.to_q", after_nodes)
        # The split replacements are what a reader would otherwise mistake for the model's own.
        self.assertIn("blocks.0.proj_in.linears.0", after_nodes)
        self.assertIn("blocks.0.attn.to_out.linears.0", after_nodes)


if __name__ == "__main__":
    unittest.main()
