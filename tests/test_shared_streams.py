# -*- coding: utf-8 -*-
"""A module handed one tensor under two names has to be replayed that way.

Self-attention reaches an attention module as one tensor bound to both the query stream and the
key/value stream. Whether they are the *same object* is not decoration: a fused QKV projection is
only valid when they are, so the module that owns one checks identity and refuses the call
otherwise. Boogu's does, and the projection it checks for is one DeepCompressor itself fuses.

Caching each stream separately loses that. The numbers survive, the identity does not, and the
replay hands back two tensors -- which is a call the model never makes and, for a fused
projection, cannot make. So the sharing is recorded when it is captured and restored when it is
extracted.
"""

import unittest
from collections import OrderedDict

import torch
import torch.nn as nn

from deepcompressor.data.cache import TensorCache, TensorsCache
from deepcompressor.dataset.action import ConcatCacheAction


def _cache(**streams: torch.Tensor) -> TensorsCache:
    """A cache holding one sample of each named stream.

    ``TensorCache.data`` is indexed by sample, which is what ``extract`` reaches into. Each stream
    is stored as its own copy, because that is what the capture leaves behind -- every stream is
    copied into its own concatenated buffer, which is exactly how the sharing gets lost.
    """
    tensors = OrderedDict()
    for name, value in streams.items():
        entry = TensorCache()
        entry.data.append(value.clone())
        entry.orig_device = value.device
        tensors[name] = entry
    return TensorsCache(tensors)


class RecordingTest(unittest.TestCase):
    def test_two_names_for_one_tensor_are_recorded(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        ConcatCacheAction._record_shared_tensors(
            {"hidden_states": shared, "encoder_hidden_states": shared}, cache
        )
        self.assertEqual(cache.aliases, {"encoder_hidden_states": "hidden_states"})

    def test_equal_but_distinct_tensors_are_not_recorded(self) -> None:
        """Equality is not identity, and it is identity the fused projection asks about."""
        first = torch.zeros(2, 4)
        cache = _cache(hidden_states=first, encoder_hidden_states=first.clone())
        ConcatCacheAction._record_shared_tensors(
            {"hidden_states": first, "encoder_hidden_states": first.clone()}, cache
        )
        self.assertEqual(cache.aliases, {})

    def test_the_first_name_wins_so_the_alias_never_points_at_itself(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(a=shared, b=shared, c=shared)
        ConcatCacheAction._record_shared_tensors({"a": shared, "b": shared, "c": shared}, cache)
        self.assertEqual(cache.aliases, {"b": "a", "c": "a"})

    def test_a_stream_that_is_not_a_tensor_is_skipped(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        ConcatCacheAction._record_shared_tensors({"hidden_states": shared, "encoder_hidden_states": None}, cache)
        self.assertEqual(cache.aliases, {})


class ExtractionTest(unittest.TestCase):
    def test_an_aliased_stream_comes_back_as_the_same_object(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        extracted = cache.extract(0, {})
        self.assertIs(
            extracted.kwargs["encoder_hidden_states"],
            extracted.kwargs["hidden_states"],
            "the two streams came back as separate objects",
        )

    def test_without_an_alias_the_streams_stay_separate(self) -> None:
        """The behaviour every other module relies on has to be untouched."""
        cache = _cache(hidden_states=torch.randn(2, 4), encoder_hidden_states=torch.randn(2, 4))
        extracted = cache.extract(0, {})
        self.assertIsNot(extracted.kwargs["encoder_hidden_states"], extracted.kwargs["hidden_states"])

    def test_the_values_are_still_right(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        extracted = cache.extract(0, {})
        self.assertTrue(torch.equal(extracted.kwargs["hidden_states"], shared))

    def test_an_alias_declared_before_its_source_still_resolves(self) -> None:
        """Resolution must not depend on the order the streams happen to be stored in."""
        shared = torch.randn(2, 4)
        cache = _cache(encoder_hidden_states=shared, hidden_states=shared)
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        extracted = cache.extract(0, {})
        self.assertIs(extracted.kwargs["encoder_hidden_states"], extracted.kwargs["hidden_states"])

    def test_a_stream_carried_differently_falls_back_instead_of_substituting(self) -> None:
        """Degrade to the old behaviour, never to the wrong tensor under the right name.

        The record says the two were one object at capture. If anything between then and here
        starts carrying them differently, substituting one for the other stops being sound -- and
        would be silent. Two separate tensors is merely what happened before this existed.
        """
        cache = _cache(hidden_states=torch.randn(2, 4), encoder_hidden_states=torch.randn(2, 4))
        cache["encoder_hidden_states"].channels_dim = 1
        cache["hidden_states"].channels_dim = -1
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        extracted = cache.extract(0, {})
        self.assertIsNot(extracted.kwargs["encoder_hidden_states"], extracted.kwargs["hidden_states"])
        self.assertTrue(torch.equal(extracted.kwargs["encoder_hidden_states"], cache["encoder_hidden_states"].data[0]))

    def test_matching_streams_still_substitute(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        for entry in cache.values():
            entry.channels_dim = -1
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        extracted = cache.extract(0, {})
        self.assertIs(extracted.kwargs["encoder_hidden_states"], extracted.kwargs["hidden_states"])

    def test_extra_keyword_arguments_are_still_passed_through(self) -> None:
        cache = _cache(hidden_states=torch.randn(2, 4))
        extracted = cache.extract(0, {"temb": 7})
        self.assertEqual(extracted.kwargs["temb"], 7)


class DerivationTest(unittest.TestCase):
    """The record has to survive every rebuild, which is where it was lost the first time.

    Fixing the capture and the extraction was not enough: the calibration search repartitions and
    reshapes the streams, rebuilding the cache around fresh ``TensorCache`` objects each time. A
    plain constructor there drops the aliases, and drops them silently -- the numbers are all
    still correct, so the loss only surfaces much later as the identity check refusing the call.
    """

    def test_deriving_keeps_the_record(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        derived = cache.derive({key: entry for key, entry in cache.items()})
        self.assertEqual(derived.aliases, cache.aliases)

    def test_a_derived_cache_still_replays_a_fused_self_attention(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        ConcatCacheAction._record_shared_tensors(
            {"hidden_states": shared, "encoder_hidden_states": shared}, cache
        )
        derived = cache.derive({key: entry for key, entry in cache.items()})
        extracted = derived.extract(0, {})
        _FusedSelfAttention()(*extracted.args, **extracted.kwargs)

    def test_a_plain_reconstruction_is_what_loses_it(self) -> None:
        """Names the mistake, so anyone who reintroduces it sees why the test is here."""
        from deepcompressor.data.cache import TensorsCache as Plain

        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        cache.aliases["encoder_hidden_states"] = "hidden_states"
        rebuilt = Plain(OrderedDict((key, entry) for key, entry in cache.items()))
        self.assertEqual(rebuilt.aliases, {}, "if this ever carries, derive() is no longer needed")


class _FusedSelfAttention(nn.Module):
    """Shaped like Boogu's: the fused projection is valid only on shared inputs, and says so."""

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        if encoder_hidden_states is not hidden_states:
            raise ValueError("Fused QKV requires self-attention inputs to be shared")
        return hidden_states * 2


class ReplayTest(unittest.TestCase):
    def test_a_fused_self_attention_can_be_replayed_from_its_cache(self) -> None:
        """The failure this exists for, end to end: capture a real call, then replay it."""
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        ConcatCacheAction._record_shared_tensors(
            {"hidden_states": shared, "encoder_hidden_states": shared}, cache
        )
        extracted = cache.extract(0, {})
        _FusedSelfAttention()(*extracted.args, **extracted.kwargs)

    def test_the_same_replay_fails_without_the_recording(self) -> None:
        """Proves the test above is testing something rather than passing by luck."""
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        extracted = cache.extract(0, {})
        with self.assertRaises(ValueError):
            _FusedSelfAttention()(*extracted.args, **extracted.kwargs)


class FileCacheTest(unittest.TestCase):
    """The record has to cross the file cache too, which is where it was lost the third time.

    A distributed run writes each layer's activations to shards and reads them back. The shard
    carried the streams and not the fact that two of them were one tensor, so a cache that was
    correct in memory came back from disk unable to replay a fused self-attention -- with, again,
    every number intact.
    """

    def _round_trip(self, cache: TensorsCache) -> TensorsCache:
        import tempfile

        from deepcompressor.app.diffusion.quant.file_cache import (
            _tensors_cache_from_file_shards,
            _tensors_cache_to_file_shard,
        )

        with tempfile.TemporaryDirectory() as dirpath:
            shard = _tensors_cache_to_file_shard(cache, dirpath=dirpath, prefix="t", memo={})
            return _tensors_cache_from_file_shards([shard], device="cpu", memo={})

    def test_the_record_survives_a_round_trip(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        ConcatCacheAction._record_shared_tensors(
            {"hidden_states": shared, "encoder_hidden_states": shared}, cache
        )
        self.assertEqual(self._round_trip(cache).aliases, {"encoder_hidden_states": "hidden_states"})

    def test_a_cache_read_back_still_replays_a_fused_self_attention(self) -> None:
        shared = torch.randn(2, 4)
        cache = _cache(hidden_states=shared, encoder_hidden_states=shared)
        ConcatCacheAction._record_shared_tensors(
            {"hidden_states": shared, "encoder_hidden_states": shared}, cache
        )
        extracted = self._round_trip(cache).extract(0, {})
        _FusedSelfAttention()(*extracted.args, **extracted.kwargs)

    def test_a_shard_written_before_this_reads_back_as_nothing_known(self) -> None:
        """An older shard has no aliases; that is silence, not a claim that they were distinct."""
        from deepcompressor.app.diffusion.quant.file_cache import _tensors_cache_from_file_shards

        import tempfile

        from deepcompressor.app.diffusion.quant.file_cache import _tensors_cache_to_file_shard

        with tempfile.TemporaryDirectory() as dirpath:
            shard = _tensors_cache_to_file_shard(_cache(a=torch.randn(2, 4)), dirpath=dirpath, prefix="t", memo={})
            shard.pop("aliases")
            self.assertEqual(_tensors_cache_from_file_shards([shard], device="cpu", memo={}).aliases, {})


if __name__ == "__main__":
    unittest.main()
