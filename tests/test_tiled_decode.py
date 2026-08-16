# -*- coding: utf-8 -*-
"""The tiled video decode against a decoder it can be checked exactly against.

A purely local decoder -- every output pixel depends on exactly one latent cell -- decodes
identically whether it sees the whole frame or a tile of it, so the tiled result must match
the direct result up to the feather's floating-point rounding. That pins the geometry: any
off-by-one in the tile split, the overlap accounting, or the trim-and-concat assembly shows
up as rows of wrong pixels, not as a tolerance failure.
"""

import pytest
import torch

from deepcompressor.app.diffusion.models.minimax_h3 import (
    _blend_video_tiles,
    _split_video_tiles,
    _tiled_video_decode,
)

RATIO = 16


def local_decode(z: torch.Tensor) -> torch.Tensor:
    """One latent cell -> one 16x16 pixel block, channels folded to 3. Purely local."""
    up = z[:, :3].repeat_interleave(RATIO, dim=-2).repeat_interleave(RATIO, dim=-1)
    return up * 0.5 + 0.1


@pytest.mark.parametrize(
    "h_lat, w_lat",
    [
        (24, 40),  # 384x640, the calibration canvas: 2x3 tiles
        (48, 84),  # 768x1344, the native canvas: more tiles, uneven overlaps
        (16, 16),  # exactly one tile: the pass-through path
        (8, 12),   # smaller than one tile
    ],
)
def test_tiled_matches_direct_for_a_local_decoder(h_lat, w_lat):
    torch.manual_seed(0)
    z = torch.randn(1, 8, 5, h_lat, w_lat)
    direct = local_decode(z).float()
    tiled = _tiled_video_decode(local_decode, z, ratio=RATIO)
    assert tiled.shape == direct.shape
    # The feather blends identical values on the seams; only rounding may differ.
    assert torch.allclose(tiled, direct, atol=1e-5), (tiled - direct).abs().max()


def test_split_tiles_covers_the_input_exactly():
    for length in (384, 640, 768, 1344, 256, 200):
        starts, lens, overlaps = _split_video_tiles(length, 256, 64, RATIO)
        assert starts[0] == 0
        assert starts[-1] + lens[-1] == max(length, lens[-1]) or lens == [length]
        if len(starts) > 1:
            assert starts[-1] + lens[-1] == length
            for i in range(len(starts) - 1):
                assert starts[i] + lens[i] - starts[i + 1] == overlaps[i]
                assert overlaps[i] % RATIO == 0


def test_blend_is_a_convex_combination():
    a = torch.full((1, 3, 2, 8, 8), 2.0)
    b = torch.full((1, 3, 2, 8, 8), 4.0)
    out = _blend_video_tiles(a, b, 8, dim=-1)
    assert out.shape[-1] == 8
    assert out.min() >= 2.0 and out.max() <= 4.0
    assert out[..., 0].allclose(torch.tensor(2.0))  # start of the overlap is all a
