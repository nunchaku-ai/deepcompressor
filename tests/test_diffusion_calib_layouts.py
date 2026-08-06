# -*- coding: utf-8 -*-
"""The calibration collector knows nothing about any model; it asks the plugins.

These cover the questions it asks - how a call of the whole denoiser is recorded, which
activations to cache around a module the passes replay, how a block is called back from them,
and what it returns - through a plugin that stands in for a model, so that a model without a
checkpoint on this machine still exercises the machinery.
"""

import unittest
from dataclasses import MISSING
from unittest import mock

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.dataset import calib as calib_module
from deepcompressor.app.diffusion.dataset.calib import (
    DiffusionCalibCacheLoader,
    DiffusionConcatCacheAction,
)
from deepcompressor.app.diffusion.dataset.collect import utils as collect_module
from deepcompressor.app.diffusion.dataset.collect.utils import CollectHook
from deepcompressor.app.diffusion.models import DiffusionModelPlugin, ModelPluginRegistry
from deepcompressor.app.diffusion.models.base import (
    ActivationCacheLayout,
    BlockReplayLayout,
    CachedActivation,
    CachedArgument,
    DenoiserCallLayout,
)


class _DualStreamBlock(nn.Module):
    """A block whose two streams both come from the block before it."""


class _CarriedStreamBlock(nn.Module):
    """A block handed one stream unchanged, plus a modulation and a rope from the caller."""


_CARRIED_LAYOUT = BlockReplayLayout(
    args=(
        ("hidden_states", CachedArgument.STREAMED),
        ("encoder_hidden_states", CachedArgument.CARRIED),
        ("temb", CachedArgument.LIVE),
        ("rotary_emb", CachedArgument.LIVE),
    ),
    outputs=("hidden_states",),
    activation_kwargs=("hidden_states", "encoder_hidden_states", "temb"),
)


class _LayoutPlugin(DiffusionModelPlugin):
    names = ("unit-calib-layout",)
    family = "unit"

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        raise NotImplementedError

    def block_types(self):
        return (_DualStreamBlock, _CarriedStreamBlock)

    def block_replay_layout(self, module):
        if isinstance(module, _CarriedStreamBlock):
            return _CARRIED_LAYOUT
        return super().block_replay_layout(module)

    def activation_cache_layout(self, module):
        if isinstance(module, _CarriedStreamBlock):
            return ActivationCacheLayout(
                inputs={
                    "hidden_states": CachedActivation(channels_dim=-1, linear_reshape=True),
                    "encoder_hidden_states": CachedActivation(),
                },
                outputs=CachedActivation(channels_dim=-1),
            )
        return super().activation_cache_layout(module)


class CalibLayoutTestCase(unittest.TestCase):
    def setUp(self) -> None:
        registry = ModelPluginRegistry()
        registry.register(_LayoutPlugin)
        patcher = mock.patch.object(calib_module, "model_plugin_registry", registry)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.loader = object.__new__(DiffusionCalibCacheLoader)


class BlockReplayTest(CalibLayoutTestCase):
    def test_a_streamed_argument_is_saved_only_for_the_first_block(self) -> None:
        block, hidden, encoder = _DualStreamBlock(), torch.randn(2, 4, 8), torch.randn(2, 3, 8)

        recorded = self.loader._convert_layer_inputs(block, (hidden, encoder), {}, save_all=True)
        self.assertTrue(torch.equal(recorded.args[0], hidden))
        self.assertTrue(torch.equal(recorded.args[1], encoder))

        restreamed = self.loader._convert_layer_inputs(block, (hidden, encoder), {}, save_all=False)
        self.assertEqual(list(restreamed.args), [MISSING, MISSING])

    def test_a_carried_argument_is_saved_for_every_block(self) -> None:
        block = _CarriedStreamBlock()
        hidden, encoder, temb = torch.randn(2, 4, 8), torch.randn(2, 3, 8), torch.randn(2, 8)
        rope = (torch.randn(4, 2), torch.randn(4, 2))

        recorded = self.loader._convert_layer_inputs(
            block, (hidden, encoder, temb, rope), {}, save_all=False
        )
        self.assertIs(recorded.args[0], MISSING)
        self.assertTrue(torch.equal(recorded.args[1], encoder))
        # A live argument the caller will supply again is passed through untouched.
        self.assertIs(recorded.args[2], temb)
        self.assertIs(recorded.args[3], rope)

    def test_a_live_argument_the_block_was_not_given_is_left_to_the_caller(self) -> None:
        block, hidden, encoder = _CarriedStreamBlock(), torch.randn(2, 4, 8), torch.randn(2, 3, 8)

        recorded = self.loader._convert_layer_inputs(block, (hidden, encoder), {}, save_all=False)
        self.assertEqual(list(recorded.args[2:]), [MISSING, MISSING])

    def test_arguments_are_taken_by_keyword_as_readily_as_by_position(self) -> None:
        block, hidden, encoder = _CarriedStreamBlock(), torch.randn(2, 4, 8), torch.randn(2, 3, 8)
        rope = (torch.randn(4, 2), torch.randn(4, 2))

        recorded = self.loader._convert_layer_inputs(
            block,
            (),
            {"hidden_states": hidden, "encoder_hidden_states": encoder, "rotary_emb": rope},
            save_all=False,
        )
        self.assertTrue(torch.equal(recorded.args[1], encoder))
        self.assertIs(recorded.args[3], rope)
        self.assertEqual(recorded.kwargs, {})

    def test_outputs_are_mapped_onto_the_arguments_they_feed(self) -> None:
        hidden, encoder = torch.randn(2, 4, 8), torch.randn(2, 3, 8)

        dual = self.loader._convert_layer_outputs(_DualStreamBlock(), (encoder, hidden))
        self.assertTrue(torch.equal(dual[0], hidden))
        self.assertTrue(torch.equal(dual[1], encoder))

        # A block that returns one tensor returns the stream it was handed.
        carried = self.loader._convert_layer_outputs(_CarriedStreamBlock(), hidden)
        self.assertEqual(list(carried), [0])
        self.assertTrue(torch.equal(carried[0], hidden))

    def test_a_module_that_is_not_a_block_keeps_its_positional_tail(self) -> None:
        recorded = self.loader._convert_layer_inputs(
            nn.Linear(8, 8), (torch.randn(2, 8), "tail"), {}, save_all=False
        )
        self.assertEqual(list(recorded.args), [MISSING, "tail"])


class ActivationCacheTest(CalibLayoutTestCase):
    def test_a_declared_layout_becomes_the_cache_of_a_replayed_module(self) -> None:
        cache = self.loader._init_cache("block", _CarriedStreamBlock())
        self.assertEqual(list(cache.inputs.keys()), ["hidden_states", "encoder_hidden_states"])
        self.assertEqual(cache.inputs["hidden_states"].channels_dim, -1)
        self.assertEqual(cache.outputs[0].channels_dim, -1)

    def test_a_linear_still_describes_its_own_activations(self) -> None:
        cache = self.loader._init_cache("proj", nn.Linear(8, 8))
        self.assertEqual(cache.inputs[0].channels_dim, -1)

    def test_a_module_no_plugin_declares_is_rejected(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "is not supported"):
            self.loader._init_cache("container", _DualStreamBlock())

    def test_a_deferred_channels_dim_is_settled_by_the_first_tensor(self) -> None:
        action = DiffusionConcatCacheAction("cpu")
        for rank, expected in ((3, -1), (4, 1)):
            with self.subTest(rank=rank):
                cache = self.loader._init_cache("block", _CarriedStreamBlock()).inputs
                self.assertIsNone(cache["encoder_hidden_states"].channels_dim)
                encoder = torch.randn(*([2] * rank))
                action.info("block", _CarriedStreamBlock(), {"encoder_hidden_states": encoder}, cache)
                self.assertEqual(cache["encoder_hidden_states"].channels_dim, expected)
                # A dimension the plugin stated is not second-guessed by the tensors that arrive.
                self.assertEqual(cache["hidden_states"].channels_dim, -1)


class _DiTDenoiser(nn.Module):
    def forward(self, hidden_states, encoder_hidden_states=None, timestep=None):
        return hidden_states


class _UNetStyleDenoiser(nn.Module):
    def forward(self, sample, timestep=None):
        return sample


class _MisdeclaredDenoiser(nn.Module):
    def forward(self, hidden_states):
        return hidden_states


class _DenoiserPlugin(DiffusionModelPlugin):
    names = ("unit-denoiser",)
    family = "unit"

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        raise NotImplementedError

    def model_types(self):
        return (_DiTDenoiser, _UNetStyleDenoiser, _MisdeclaredDenoiser)

    def denoiser_call_layout(self, module):
        if isinstance(module, _UNetStyleDenoiser):
            return DenoiserCallLayout(leading_argument="sample", per_batch_arguments=("timestep",))
        if isinstance(module, _MisdeclaredDenoiser):
            return DenoiserCallLayout(leading_argument="latents")
        return super().denoiser_call_layout(module)

    def trim_calib_sample(self, module, sample):
        sample["input_kwargs"]["encoder_hidden_states"] = torch.zeros(1)


class CollectHookTest(unittest.TestCase):
    def setUp(self) -> None:
        registry = ModelPluginRegistry()
        registry.register(_DenoiserPlugin)
        patcher = mock.patch.object(collect_module, "model_plugin_registry", registry)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_one_call_becomes_one_sample_per_batch_element(self) -> None:
        hook = CollectHook()
        denoiser, hidden = _DiTDenoiser(), torch.randn(3, 4, 8)
        encoder = torch.randn(3, 2, 8)

        hook(denoiser, (hidden,), {"encoder_hidden_states": encoder}, hidden)

        self.assertEqual(len(hook.caches), 3)
        for index, sample in enumerate(hook.caches):
            self.assertTrue(torch.equal(sample["input_args"][0], hidden[index : index + 1]))
            self.assertTrue(
                torch.equal(sample["input_kwargs"]["encoder_hidden_states"], encoder[index : index + 1])
            )

    def test_an_argument_given_once_for_the_batch_is_broadcast_before_splitting(self) -> None:
        hook = CollectHook()
        denoiser, latents = _UNetStyleDenoiser(), torch.randn(2, 4)

        hook(denoiser, (latents,), {"timestep": 7}, latents)

        self.assertEqual(len(hook.caches), 2)
        for index, sample in enumerate(hook.caches):
            self.assertEqual(sample["input_kwargs"]["timestep"].item(), 7)
            self.assertTrue(torch.equal(sample["input_args"][0], latents[index : index + 1]))

    def test_a_denoiser_called_without_its_leading_argument_says_so(self) -> None:
        hook = CollectHook()
        with self.assertRaisesRegex(ValueError, "recorded against"):
            hook(_MisdeclaredDenoiser(), (torch.randn(1, 4),), {}, None)

    def test_the_model_is_only_asked_to_trim_when_redundancy_is_unwanted(self) -> None:
        denoiser, hidden = _DiTDenoiser(), torch.randn(1, 4, 8)
        encoder = torch.randn(1, 2, 8)

        kept = CollectHook()
        kept(denoiser, (hidden,), {"encoder_hidden_states": encoder}, hidden)
        self.assertEqual(kept.caches[0]["input_kwargs"]["encoder_hidden_states"].shape, (1, 2, 8))

        trimmed = CollectHook(zero_redundancy=True)
        trimmed(denoiser, (hidden,), {"encoder_hidden_states": encoder}, hidden)
        self.assertEqual(trimmed.caches[0]["input_kwargs"]["encoder_hidden_states"].shape, (1,))


if __name__ == "__main__":
    unittest.main()
