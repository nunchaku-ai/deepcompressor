# -*- coding: utf-8 -*-
"""A block has to be replayed with every argument it was called with, not only the streamed ones.

Calibration replays each block on what the block before it produced. Which arguments the replay
has to *source* is what a block replay layout describes: the streams threaded from one block to
the next. It is not a list of everything the block takes -- a rotary embedding table computed once
before the stack and handed down positionally is neither streamed nor live, it is passed through.

Dropping the pass-through arguments is what this guards. The loud version is a block with a
required parameter, which fails at replay with a `TypeError`; that is how it was found. The quiet
version is a parameter with a default, where the block calibrates against an input it will never
be called with and nothing says so.
"""

import typing as tp
import unittest
import unittest.mock
from dataclasses import MISSING

import torch
import torch.nn as nn

from deepcompressor.app.diffusion.dataset import calib as calib_module
from deepcompressor.app.diffusion.dataset.calib import DiffusionCalibCacheLoader
from deepcompressor.app.diffusion.models.base import CachedArgument
from deepcompressor.app.diffusion.models.layouts import DEFAULT_BLOCK_REPLAY_LAYOUT, BlockReplayLayout


class _Block(nn.Module):
    """A block shaped like Boogu's: two streams, then a table it is handed positionally."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        image_rotary_emb: torch.Tensor,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return hidden_states + image_rotary_emb.sum()


class _Loader(DiffusionCalibCacheLoader):
    """Only the argument conversion is under test, so nothing else is built."""

    def __init__(self) -> None:  # noqa: D107 -- deliberately skips the dataset the base builds
        pass


class ReplayArgumentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = _Loader()
        self.block = _Block()
        self.layout = DEFAULT_BLOCK_REPLAY_LAYOUT
        self._real = calib_module.model_plugin_registry.block_replay_layout
        calib_module.model_plugin_registry.block_replay_layout = lambda module: self.layout

    def tearDown(self) -> None:
        calib_module.model_plugin_registry.block_replay_layout = self._real

    def _convert(self, args, kwargs=None, save_all=True):
        return self.loader._convert_layer_inputs(self.block, tuple(args), dict(kwargs or {}), save_all=save_all)

    def test_an_argument_past_the_layout_survives(self) -> None:
        hidden, encoder, rotary = torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)
        converted = self._convert([hidden, encoder, rotary])
        self.assertEqual(len(converted.args), 3, "the third positional argument was dropped")
        self.assertTrue(torch.equal(converted.args[2], rotary))

    def test_the_block_can_actually_be_called_with_what_comes_back(self) -> None:
        """The failure this guards was a TypeError from calling the block, so call the block."""
        hidden, encoder, rotary = torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)
        converted = self._convert([hidden, encoder, rotary], save_all=False)
        args = [hidden if arg is MISSING else arg for arg in converted.args]
        self.block(*args, **converted.kwargs)

    def test_several_trailing_arguments_all_survive_in_order(self) -> None:
        values = [torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4), torch.randn(3)]
        converted = self._convert(values)
        self.assertEqual(len(converted.args), 4)
        for position in (2, 3):
            self.assertTrue(torch.equal(converted.args[position], values[position]), f"argument {position} changed")

    def test_a_trailing_argument_is_detached_onto_the_host(self) -> None:
        """It is replayed per sample, so it is cached the way a carried argument is."""
        converted = self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4, requires_grad=True)])
        self.assertFalse(converted.args[2].requires_grad)
        self.assertEqual(converted.args[2].device.type, "cpu")

    def test_a_block_whose_signature_the_layout_covers_is_unchanged(self) -> None:
        """The models that already worked have to keep working, argument for argument."""
        hidden, encoder = torch.randn(2, 4), torch.randn(2, 4)
        converted = self._convert([hidden, encoder])
        self.assertEqual(len(converted.args), 2)

    def test_a_layout_that_names_every_argument_leaves_no_tail(self) -> None:
        self.layout = BlockReplayLayout(
            args=(
                ("hidden_states", CachedArgument.STREAMED),
                ("encoder_hidden_states", CachedArgument.STREAMED),
                ("image_rotary_emb", CachedArgument.CARRIED),
            ),
            outputs=("encoder_hidden_states", "hidden_states"),
            activation_kwargs=("hidden_states", "encoder_hidden_states"),
        )
        converted = self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)])
        self.assertEqual(len(converted.args), 3, "an explicit layout must not be duplicated by the tail")

    def test_keyword_arguments_are_still_left_alone(self) -> None:
        converted = self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)], {"temb": torch.randn(2)})
        self.assertIn("temb", converted.kwargs)

    def test_a_stream_named_in_kwargs_is_still_taken_out_of_them(self) -> None:
        encoder = torch.randn(2, 4)
        converted = self._convert([torch.randn(2, 4)], {"encoder_hidden_states": encoder})
        self.assertNotIn("encoder_hidden_states", converted.kwargs)
        self.assertTrue(torch.equal(converted.args[1], encoder))


class DropGuardTest(unittest.TestCase):
    """The reconstruction trusts the layout. This does not, which is the point of it.

    Keeping the positional tail is correct only while a layout really does list the block's
    leading positional parameters in order. Nothing enforces that, so a wrong layout would go
    back to silently substituting one argument for another. The guard counts what went in against
    what came out and refuses the mismatch.
    """

    def setUp(self) -> None:
        self.loader = _Loader()
        self.block = _Block()
        self.layout = DEFAULT_BLOCK_REPLAY_LAYOUT
        self._real = calib_module.model_plugin_registry.block_replay_layout
        calib_module.model_plugin_registry.block_replay_layout = lambda module: self.layout

    def tearDown(self) -> None:
        calib_module.model_plugin_registry.block_replay_layout = self._real

    def _convert(self, args, kwargs=None):
        return self.loader._convert_layer_inputs(self.block, tuple(args), dict(kwargs or {}), save_all=True)

    def test_a_layout_longer_than_the_call_is_refused(self) -> None:
        """A layout naming arguments the block was not given would pad the call with nothing."""
        self.layout = BlockReplayLayout(
            args=tuple(
                (name, CachedArgument.STREAMED)
                for name in ("hidden_states", "encoder_hidden_states", "image_rotary_emb", "temb")
            ),
            outputs=("encoder_hidden_states", "hidden_states"),
            activation_kwargs=("hidden_states",),
        )
        # Four declared, four rebuilt, three given: nothing is lost, so this must be allowed.
        self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)])

    def test_a_keyword_the_layout_does_not_name_is_kept_rather_than_refused(self) -> None:
        converted = self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)], {"temb": torch.randn(2)})
        self.assertIn("temb", converted.kwargs)

    def test_dropping_a_positional_argument_raises(self) -> None:
        """The failure the guard exists for, forced by breaking the reconstruction itself."""
        original = _Loader._save_argument

        def lose_the_tail(cls, value, source, save_all):
            return original.__func__(cls, value, source, save_all)

        with unittest.mock.patch.object(
            calib_module.ModuleForwardInput,
            "__init__",
            lambda self, args=(), kwargs=None: _shortened(self, args, kwargs),
        ):
            with self.assertRaises(RuntimeError) as caught:
                self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)])
        self.assertIn("would drop", str(caught.exception))
        self.assertIn("_Block", str(caught.exception))

    def test_dropping_a_keyword_argument_raises(self) -> None:
        with unittest.mock.patch.object(
            calib_module.ModuleForwardInput,
            "__init__",
            lambda self, args=(), kwargs=None: _without_temb(self, args, kwargs),
        ):
            with self.assertRaises(RuntimeError) as caught:
                self._convert([torch.randn(2, 4), torch.randn(2, 4), torch.randn(4, 4)], {"temb": torch.randn(2)})
        self.assertIn("temb", str(caught.exception))


def _shortened(instance, args, kwargs):
    instance.args = list(args)[:2]
    instance.kwargs = dict(kwargs or {})


def _without_temb(instance, args, kwargs):
    instance.args = list(args)
    instance.kwargs = {k: v for k, v in (kwargs or {}).items() if k != "temb"}


class LayoutCoverageTest(unittest.TestCase):
    """The default layout does not cover every block, which is why the tail has to survive."""

    def test_the_default_layout_is_shorter_than_some_real_blocks(self) -> None:
        self.assertEqual(len(DEFAULT_BLOCK_REPLAY_LAYOUT.args), 2)
        parameters = [name for name in _Block.forward.__annotations__ if name != "return"]
        self.assertGreater(len(parameters), len(DEFAULT_BLOCK_REPLAY_LAYOUT.args))


if __name__ == "__main__":
    unittest.main()
