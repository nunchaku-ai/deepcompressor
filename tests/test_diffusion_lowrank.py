# -*- coding: utf-8 -*-

import types
import unittest
from unittest import mock

import torch.nn as nn

from deepcompressor.app.diffusion.nn.struct import DiffusionFeedForwardStruct
from deepcompressor.app.diffusion.quant.lowrank import LowRankBranchTask, calibrate_low_rank_branch_task
from deepcompressor.data.cache import IOTensorsCache, TensorCache


class DiffusionLowRankTest(unittest.TestCase):
    def test_split_up_projections_belong_to_one_input_group(self) -> None:
        ffn = object.__new__(DiffusionFeedForwardStruct)
        ffn.up_proj_names = ["block.ff.linear_in.linears.0", "block.ff.linear_in.linears.1"]
        ffn.down_proj_names = ["block.ff.linear_out"]
        ffn.config = types.SimpleNamespace(num_experts=1)

        self.assertEqual(
            ffn.input_group_id("block.ff.linear_in.linears.1", "up_proj"),
            ffn.input_group_id("block.ff.linear_in.linears.0", "up_proj"),
        )
        self.assertNotEqual(
            ffn.input_group_id("block.ff.linear_out", "down_proj"),
            ffn.input_group_id("block.ff.linear_in.linears.0", "up_proj"),
        )

    def test_low_rank_task_uses_explicit_input_cache_name(self) -> None:
        module = nn.Linear(4, 3)
        task = LowRankBranchTask(
            module_key="transformer_ffn_up_proj",
            module_name="block.ff.linear_in.linears.1",
            input_cache_name="block.ff.linear_in.linears.0",
            module_names=["block.ff.linear_in.linears.1"],
            modules=[module],
            eval_name="block.ff.linear_in.linears.1",
            eval_cache_name="block.ff.linear_in.linears.0",
            eval_module=module,
            eval_kwargs=None,
            channels_dim=-1,
        )
        inputs = TensorCache()
        layer_cache = {task.input_cache_name: IOTensorsCache(inputs=inputs)}
        config = types.SimpleNamespace(
            enabled_extra_wgts=False,
            wgts=object(),
            ipts=object(),
            develop_dtype=None,
        )

        with (
            mock.patch("deepcompressor.app.diffusion.quant.lowrank.DiffusionWeightQuantizer") as quantizer_cls,
            mock.patch("deepcompressor.app.diffusion.quant.lowrank.DiffusionActivationQuantizer"),
        ):
            quantizer_cls.return_value.calibrate_low_rank.return_value.state_dict.return_value = {"ok": True}
            state = calibrate_low_rank_branch_task(task, config, layer_cache)

        self.assertEqual(state, {"ok": True})
        call = quantizer_cls.return_value.calibrate_low_rank.call_args
        self.assertIs(call.kwargs["inputs"], layer_cache[task.input_cache_name].inputs)
        self.assertIs(call.kwargs["eval_inputs"], layer_cache[task.input_cache_name].inputs)


if __name__ == "__main__":
    unittest.main()
