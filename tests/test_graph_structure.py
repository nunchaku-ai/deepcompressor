# -*- coding: utf-8 -*-

import unittest

import torch
import torch.nn as nn

from deepcompressor.graph.probe import probe_module
from deepcompressor.graph.structure import _infer_role, derive_structure_evidence


class _DeclaredBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.k_proj = nn.Linear(4, 4)
        self.out_proj = nn.Linear(4, 4)

    def forward(self, inputs):
        return self.out_proj(self.q_proj(inputs) + self.k_proj(inputs))


class _DeclaredModel(nn.Module):
    _repeated_blocks = ("_DeclaredBlock",)
    _skip_layerwise_casting_patterns = ("norm",)

    def __init__(self) -> None:
        super().__init__()
        self.x_embedder = nn.Linear(4, 4)
        self.blocks = nn.ModuleList((_DeclaredBlock(), _DeclaredBlock()))
        self.norm = nn.LayerNorm(4)
        self.proj_out = nn.Linear(4, 4)

    def forward(self, inputs):
        hidden = self.x_embedder(inputs)
        for block in self.blocks:
            hidden = block(hidden)
        return self.proj_out(self.norm(hidden))


class GraphStructureTest(unittest.TestCase):
    def test_evidence_cascade_derives_blocks_boundaries_roles_and_sharing(self) -> None:
        model = _DeclaredModel()
        trace = probe_module(model, torch.randn(2, 4))

        evidence = derive_structure_evidence(model, trace)

        self.assertEqual(evidence.declared_block_types, ("_DeclaredBlock",))
        self.assertEqual(evidence.block_paths, ("blocks.0", "blocks.1"))
        self.assertEqual(evidence.prev_module_paths, ("x_embedder",))
        self.assertEqual(evidence.post_module_paths, ("proj_out",))
        self.assertIn(("blocks.0.q_proj", "blocks.0.k_proj"), evidence.shared_input_groups)
        self.assertEqual(evidence.roles["x_embedder"], "input_embed")
        self.assertEqual(evidence.roles["blocks.0.q_proj"], "attn_qkv_proj")
        self.assertEqual(evidence.roles["proj_out"], "output_embed")

    def test_time_caption_children_use_time_embedding_role(self) -> None:
        self.assertEqual(_infer_role("time_caption_embed.timestep_embedder.linear_1"), "time_embed")


if __name__ == "__main__":
    unittest.main()
