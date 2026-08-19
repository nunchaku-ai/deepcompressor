# -*- coding: utf-8 -*-

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepcompressor.graph.probe import probe_module
from deepcompressor.graph.patterns import discover_graph_transforms
from deepcompressor.graph.spec import GraphTransformSpec
from deepcompressor.graph.transform import (
    _assert_tree_close,
    assert_transform_equivalent,
    prune_graph_transform_sources,
)
from deepcompressor.graph.workflow import prepare_graph_transforms
from deepcompressor.nn.patch.linear import (
    ConcatLinear,
    FusedSwiGLUFeedForward,
    ShiftedLinear,
    SplitOutputLinear,
)


class _PlainProcessor:
    def __init__(self) -> None:
        self.q = nn.Linear(4, 4)
        self.k = nn.Linear(4, 2)
        self.v = nn.Linear(4, 2)


class _ProbeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.processor = _PlainProcessor()
        self.down = nn.Linear(4, 3)
        self.cat_proj = nn.Linear(6, 4)
        self.split_proj = nn.Linear(4, 6)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        q = self.processor.q(inputs)
        k = self.processor.k(inputs)
        v = self.processor.v(inputs)
        activated = F.silu(inputs)
        down = self.down(activated)
        projected = self.cat_proj(torch.cat((down, down), dim=-1))
        first, second = self.split_proj(projected).split((2, 4), dim=-1)
        return q + torch.cat((k, v), dim=-1) + first.mean() + second.mean()


class _FusableProcessor(_PlainProcessor):
    _deepcompressor_qkv_dispatch = "target_presence"

    def project(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if hasattr(self, "qkv"):
            return self.qkv.split_outputs(self.qkv(inputs))
        return self.q(inputs), self.k(inputs), self.v(inputs)


class _FusableQKVModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.processor = _FusableProcessor()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        q, k, v = self.processor.project(inputs)
        return q + torch.cat((k, v), dim=-1)


class _NativeFusableAttention(nn.Module):
    fused_projections = False

    def __init__(self) -> None:
        super().__init__()
        self.to_q = nn.Linear(4, 4)
        self.to_k = nn.Linear(4, 4)
        self.to_v = nn.Linear(4, 4)
        self.add_q_proj = nn.Linear(4, 4)
        self.add_k_proj = nn.Linear(4, 4)
        self.add_v_proj = nn.Linear(4, 4)

    def fuse_projections(self, fuse: bool = True) -> None:
        self.to_qkv = nn.Linear(4, 12)
        with torch.no_grad():
            self.to_qkv.weight.copy_(torch.cat((self.to_q.weight, self.to_k.weight, self.to_v.weight)))
            self.to_qkv.bias.copy_(torch.cat((self.to_q.bias, self.to_k.bias, self.to_v.bias)))
        self.to_added_qkv = nn.Linear(4, 12)
        with torch.no_grad():
            self.to_added_qkv.weight.copy_(
                torch.cat((self.add_q_proj.weight, self.add_k_proj.weight, self.add_v_proj.weight))
            )
            self.to_added_qkv.bias.copy_(
                torch.cat((self.add_q_proj.bias, self.add_k_proj.bias, self.add_v_proj.bias))
            )
        self.fused_projections = fuse

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        context = inputs.clone()
        if self.fused_projections:
            return sum(self.to_qkv(inputs).chunk(3, dim=-1)) + sum(
                self.to_added_qkv(context).chunk(3, dim=-1)
            )
        return (
            self.to_q(inputs)
            + self.to_k(inputs)
            + self.to_v(inputs)
            + self.add_q_proj(context)
            + self.add_k_proj(context)
            + self.add_v_proj(context)
        )


class _SequenceConcatModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 6)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        joined = torch.cat((inputs, inputs), dim=1)
        projected = self.proj(joined)
        first, second = projected.split((2, 4), dim=-1)
        return first.mean() + second.mean()


class _SwiGLUActivation(nn.Module):
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up


class _SwiGLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(4, 8)
        self.linear_2 = nn.Linear(8, 4)
        self.linear_3 = nn.Linear(4, 8)
        self.activation = _SwiGLUActivation()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.activation(self.linear_1(inputs), self.linear_3(inputs)))


class _SwiGLUModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ff = _SwiGLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.ff(inputs)


class _NamedSwiGLU(_SwiGLU):
    def __init__(self) -> None:
        super().__init__()
        self.swiglu = self.activation.forward
        del self.activation

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.swiglu(self.linear_1(inputs), self.linear_3(inputs)))


class _DeclaredStorageReuseModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Identity()
        self.second = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        storage = inputs.clone()
        first = self.first(storage.view_as(storage))
        second = self.second(storage.view_as(storage))
        return first + second


class _ChunkActivation(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate, up = inputs.chunk(2, dim=-1)
        return F.silu(gate) * up


class _NestedSplitModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 12)
        self.activation = _ChunkActivation()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        qkv, mlp = self.proj(inputs).split((6, 6), dim=-1)
        q, k, v = qkv.chunk(3, dim=-1)
        return q.mean() + k.mean() + v.mean() + self.activation(mlp).mean()


class GraphProbeTest(unittest.TestCase):
    def test_low_precision_equivalence_gate_allows_rounding_but_rejects_drift(self) -> None:
        expected = torch.linspace(-1, 1, 1024, dtype=torch.bfloat16)

        _assert_tree_close(expected + 0.0078125, expected, rtol=1e-5, atol=1e-6)
        with self.assertRaises(AssertionError):
            _assert_tree_close(expected + 0.25, expected, rtol=1e-5, atol=1e-6)

    def test_probe_does_not_merge_distinct_tensors_that_reuse_storage(self) -> None:
        model = _DeclaredStorageReuseModel()
        trace = probe_module(model, torch.randn(2, 4))
        calls = {call.path: call for call in trace.modules if call.path in {"first", "second"}}

        self.assertNotEqual(calls["first"].inputs, calls["second"].inputs)

    def test_probe_captures_non_module_owner_and_tensor_boundaries(self) -> None:
        trace = probe_module(_ProbeModel(), torch.randn(2, 4), probe_config={"case": "unit"})
        paths = {call.path for call in trace.modules}

        self.assertIn("processor.q", paths)
        self.assertIn("processor.k", paths)
        self.assertIn("processor.v", paths)
        cat_calls = [call for call in trace.operators if "cat" in call.op.lower()]
        split_calls = [call for call in trace.operators if "split" in call.op.lower()]
        self.assertTrue(any(call.metadata.get("widths") == [3, 3] for call in cat_calls))
        self.assertTrue(any(call.metadata.get("sections") == [2, 4] for call in split_calls))
        self.assertEqual(len(trace.fingerprint), 64)

        repeated = probe_module(_ProbeModel(), torch.randn(2, 4), probe_config={"case": "different"})
        self.assertEqual(trace.fingerprint, repeated.fingerprint)

    def test_transform_spec_round_trip_and_fingerprint_validation(self) -> None:
        trace = probe_module(_ProbeModel(), torch.randn(1, 4))
        spec = GraphTransformSpec(model="probe", graph_fingerprint=trace.fingerprint)
        with tempfile.TemporaryDirectory() as dirpath:
            path = Path(dirpath) / "graph.yaml"
            spec.dump(path)
            loaded = GraphTransformSpec.load(path)

        self.assertEqual(loaded, spec)
        loaded.validate_trace(trace)

    def test_patterns_find_all_non_swiglu_families_and_transform_equivalently(self) -> None:
        model = _ProbeModel()
        inputs = torch.randn(2, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)

        self.assertTrue({"split_input", "split_output", "shift_unsigned"}.issubset(
            {transform.kind for transform in spec.transforms}
        ))
        self.assertIn("owner does not declare fused-QKV dispatch", {item.reason for item in spec.skipped})
        assert_transform_equivalent(
            model,
            spec,
            inputs,
            trace=trace,
            kinds={"split_input", "split_output", "shift_unsigned"},
        )
        self.assertIsInstance(model.cat_proj, ConcatLinear)
        self.assertIsInstance(model.split_proj, SplitOutputLinear)
        self.assertIsInstance(model.down, ShiftedLinear)
        self.assertTrue(model.down.linear.unsigned)

    def test_sequence_axis_concat_is_not_rewritten_as_linear_feature_partitions(self) -> None:
        model = _SequenceConcatModel()
        inputs = torch.randn(2, 3, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)

        self.assertNotIn("split_input", {transform.kind for transform in spec.transforms})
        self.assertIn("split_input", {item.kind for item in spec.skipped})

    def test_split_output_flattens_same_scope_partitions_only(self) -> None:
        model = _NestedSplitModel()
        inputs = torch.randn(2, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)
        split = next(transform for transform in spec.transforms if transform.kind == "split_output")

        self.assertEqual(split.parameters["widths"], [2, 2, 2, 6])
        assert_transform_equivalent(model, spec, inputs, trace=trace)

    def test_swiglu_pattern_replaces_feed_forward_equivalently(self) -> None:
        model = _SwiGLUModel()
        inputs = torch.randn(3, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)

        self.assertEqual([transform.kind for transform in spec.transforms], ["fuse_swiglu"])
        assert_transform_equivalent(model, spec, inputs, trace=trace)
        self.assertIsInstance(model.ff, FusedSwiGLUFeedForward)

    def test_swiglu_pattern_accepts_named_swiglu_callable(self) -> None:
        model = nn.Sequential(_NamedSwiGLU())
        inputs = torch.randn(3, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)

        assert_transform_equivalent(model, spec, inputs, trace=trace)
        self.assertIsInstance(model[0], FusedSwiGLUFeedForward)

    def test_qkv_pattern_handles_plain_processor_owner_equivalently(self) -> None:
        model = _FusableQKVModel()
        inputs = torch.randn(2, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)

        self.assertEqual([transform.kind for transform in spec.transforms], ["fuse_qkv"])
        assert_transform_equivalent(model, spec, inputs, trace=trace)
        self.assertTrue(hasattr(model.processor, "q"))
        prune_graph_transform_sources(model, spec, verification_args=(inputs,))
        self.assertFalse(hasattr(model.processor, "q"))
        self.assertTrue(hasattr(model.processor, "qkv"))

    def test_native_qkv_dispatch_survives_source_pruning(self) -> None:
        model = _NativeFusableAttention()
        inputs = torch.randn(2, 4)
        trace = probe_module(model, inputs)
        spec = discover_graph_transforms(trace, model)

        transforms = [item for item in spec.transforms if item.kind == "fuse_qkv"]
        self.assertEqual({item.target for item in transforms}, {"to_qkv", "to_added_qkv"})
        self.assertTrue(all(item.parameters["dispatch"] == "native_fuse_projections" for item in transforms))
        assert_transform_equivalent(model, spec, inputs, trace=trace)
        prune_graph_transform_sources(model, spec, verification_args=(inputs,))
        self.assertTrue(model.fused_projections)
        self.assertFalse(hasattr(model, "to_q"))
        self.assertFalse(hasattr(model, "add_q_proj"))

    def test_workflow_refreshes_then_validates_committed_spec(self) -> None:
        inputs = torch.randn(2, 4)

        def tier_resolver(path: str) -> str:
            return path if path.startswith("processor.") else "default"

        with tempfile.TemporaryDirectory() as dirpath:
            path = Path(dirpath) / "probe.graph.yaml"
            first = prepare_graph_transforms(
                _ProbeModel(),
                inputs,
                spec_path=path,
                refresh=True,
                tier_resolver=tier_resolver,
            )
            second = prepare_graph_transforms(
                _ProbeModel(),
                inputs,
                spec_path=path,
                trace=probe_module(_ProbeModel(), inputs),
                tier_resolver=tier_resolver,
            )

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
