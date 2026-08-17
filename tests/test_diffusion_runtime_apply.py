# -*- coding: utf-8 -*-
"""The rebuild contract: load the saved weights, apply the runtime halves, get the calibrated model.

Calibration mutates weights and installs runtime transforms in one motion; only the weights
reach ``model.pt``. These tests pin the other half: applying the runtime alone must leave
weights untouched, and a module rebuilt from saved weights plus the runtime application must
compute bit-for-bit what the calibrated one computes.
"""

import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.quant.lowrank import LowRankBranchTask, apply_low_rank_branch_task
from deepcompressor.app.diffusion.quant.smooth import SmoothTask, _apply_smooth_task_runtime
from deepcompressor.nn.patch.lowrank import LowRankBranch
from test_diffusion_smooth import _group, _make_config


def _branch_task(modules, names) -> LowRankBranchTask:
    return LowRankBranchTask(
        module_key="transformer_out_proj",
        module_name=names[0],
        input_cache_name=names[0],
        module_names=list(names),
        modules=list(modules),
        eval_name=names[0],
        eval_cache_name=names[0],
        eval_module=modules[0],
        eval_kwargs=None,
        channels_dim=-1,
    )


def _branch_config(rank: int = 2):
    return types.SimpleNamespace(wgts=types.SimpleNamespace(low_rank=types.SimpleNamespace(rank=rank)))


def _branch_state(in_features: int, out_features: int, rank: int = 2, seed: int = 3) -> dict:
    torch.manual_seed(seed)
    branch = LowRankBranch(in_features=in_features, out_features=out_features, rank=rank)
    for parameter in branch.parameters():
        nn.init.normal_(parameter)
    return {key: value.clone() for key, value in branch.state_dict().items()}


class BranchRuntimeContractTest(unittest.TestCase):
    """apply(subtract=False) after loading saved weights == apply(subtract=True) at calibration."""

    @torch.inference_mode()  # the production appliers run under it; copying into leaves needs it
    def _rebuild_matches(self, modules_a, modules_b, names):
        state = {names[0]: _branch_state(modules_a[0].weight.shape[1], sum(m.weight.shape[0] for m in modules_a))}
        apply_low_rank_branch_task(_branch_task(modules_a, names), _branch_config(), state)
        x = torch.randn(4, modules_a[0].weight.shape[1])
        for module_a, module_b in zip(modules_a, modules_b):
            module_b.load_state_dict(module_a.state_dict())  # what model.pt carries: subtracted weights
        apply_low_rank_branch_task(_branch_task(modules_b, names), _branch_config(), state, subtract=False)
        for module_a, module_b in zip(modules_a, modules_b):
            self.assertTrue(torch.equal(module_a.weight, module_b.weight))
            self.assertTrue(torch.equal(module_a(x), module_b(x)))

    def test_single_module(self):
        torch.manual_seed(0)
        self._rebuild_matches([nn.Linear(8, 6)], [nn.Linear(8, 6)], ["proj"])

    def test_shared_branch_splits_per_module(self):
        torch.manual_seed(1)
        self._rebuild_matches(
            [nn.Linear(8, 6), nn.Linear(8, 4)],
            [nn.Linear(8, 6), nn.Linear(8, 4)],
            ["to_q", "to_k"],
        )

    def test_runtime_apply_leaves_weights_alone(self):
        torch.manual_seed(2)
        module = nn.Linear(8, 6)
        before = module.weight.clone()
        state = {"proj": _branch_state(8, 6)}
        apply_low_rank_branch_task(_branch_task([module], ["proj"]), _branch_config(), state, subtract=False)
        self.assertTrue(torch.equal(module.weight, before))


class SmoothRuntimeContractTest(unittest.TestCase):
    """The runtime half installs what smooth_diffusion_task installs, and nothing else."""

    def test_absorbed_scale_sets_keys_and_keeps_weights(self):
        module, absorber = nn.Linear(4, 4), nn.Linear(4, 4)
        group = _group({"blocks.0.attn.to_out": module})
        task = SmoothTask(groups=[group], absorbers=[absorber])
        weights = (module.weight.clone(), absorber.weight.clone())
        cache = {group.name: torch.rand(4) + 0.5}
        _apply_smooth_task_runtime(task, _make_config(), cache)
        self.assertEqual(module.in_smooth_cache_key, group.name)
        self.assertEqual(absorber.out_smooth_cache_key, group.name)
        self.assertTrue(torch.equal(module.weight, weights[0]))
        self.assertTrue(torch.equal(absorber.weight, weights[1]))

    def test_unabsorbed_scale_becomes_a_hook(self):
        module = nn.Linear(4, 4)
        group = _group({"blocks.0.attn.to_out": module})
        task = SmoothTask(groups=[group], absorbers=[])
        cache = {group.name: torch.rand(4) + 0.5}
        with mock.patch("deepcompressor.app.diffusion.quant.smooth.ActivationSmoother") as smoother:
            _apply_smooth_task_runtime(task, _make_config(), cache)
        (scale,), kwargs = smoother.call_args
        self.assertTrue(torch.equal(scale, cache[group.name]))
        self.assertEqual(kwargs["channels_dim"], group.channels_dim)
        smoother.return_value.as_hook.return_value.register.assert_called_once_with([module])

    def test_missing_scale_is_an_error(self):
        module = nn.Linear(4, 4)
        group = _group({"blocks.0.attn.to_out": module})
        task = SmoothTask(groups=[group], absorbers=[])
        with self.assertRaises(KeyError):
            _apply_smooth_task_runtime(task, _make_config(), {})

    def test_skipped_key_installs_nothing(self):
        module = nn.Linear(4, 4)
        group = _group({"blocks.0.attn.to_out": module})
        task = SmoothTask(groups=[group], absorbers=[])
        _apply_smooth_task_runtime(task, _make_config(skips={"transformer_out_proj"}), {})
        self.assertFalse(hasattr(module, "in_smooth_cache_key"))


if __name__ == "__main__":
    unittest.main()
