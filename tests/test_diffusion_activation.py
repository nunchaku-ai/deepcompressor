# -*- coding: utf-8 -*-

import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.nn.struct import DiffusionFeedForwardStruct
from deepcompressor.app.diffusion.quant.activation import quantize_diffusion_block_activations


class DiffusionActivationTest(unittest.TestCase):
    def test_feed_forward_parent_does_not_use_attention_kv_contract(self) -> None:
        module = nn.Linear(4, 3)
        parent = object.__new__(DiffusionFeedForwardStruct)
        parent.up_proj_names = ["block.ff.linear_in"]
        parent.down_proj_names = ["block.ff.linear_out"]
        parent.up_projs = [nn.Linear(4, 4)]
        parent.config = types.SimpleNamespace(num_experts=1)
        parent.parent = None
        layer = types.SimpleNamespace(
            name="block",
            named_key_modules=lambda: [
                ("transformer_ffn_down_proj", "block.ff.linear_out", module, parent, "down_proj")
            ],
        )
        config = types.SimpleNamespace(
            ipts=object(),
            unsigned_ipts=object(),
            opts=object(),
            develop_dtype=torch.float32,
        )

        with mock.patch(
            "deepcompressor.app.diffusion.quant.activation.DiffusionActivationQuantizer"
        ) as quantizer_cls:
            quantizer_cls.return_value.is_enabled.return_value = False
            quantizers = quantize_diffusion_block_activations(layer, config, {})

        self.assertEqual(quantizers, {})
        quantizer_cls.assert_called_once()


if __name__ == "__main__":
    unittest.main()
