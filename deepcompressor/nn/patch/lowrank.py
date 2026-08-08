# -*- coding: utf-8 -*-

import os
from dataclasses import dataclass

import torch
import torch.linalg
import torch.nn as nn

from ...utils.hooks import AccumBranchHook, BaseInputPackager, BaseOutputPackager

__all__ = ["FINAL_QUALITY", "SEARCH_QUALITY", "LowRankBranch", "LowRankQuality", "lowrank_working_dtype"]


def lowrank_working_dtype() -> torch.dtype:
    """The precision the randomized decomposition runs in.

    ``svd_lowrank`` is a randomized method: it samples a subspace and refines it with power
    iterations, and its error is set by what rank truncation throws away, not by the working
    precision. The weight handed to it is bfloat16, which carries about three decimal digits,
    so promoting it to float64 cannot recover accuracy that was never in the input -- and on
    an A6000 float64 arithmetic runs at a sixty-fourth of float32.

    Measured over a smoothing grid at the shapes this sees, float32 differs from float64 by
    at most 0.007% of the approximation error, in either direction, and is about 14x faster.
    The environment variable is an escape hatch for reproducing older runs exactly, not a
    tuning knob.
    """
    if os.environ.get("DEEPCOMPRESSOR_LOWRANK_FLOAT64"):
        return torch.float64
    return torch.float32


@dataclass(frozen=True)
class LowRankQuality:
    """How hard the randomized decomposition works.

    ``svd_lowrank`` samples ``rank + oversample`` directions and refines them with ``niter``
    power iterations. Both cost time and both buy accuracy, and how much of each is worth
    paying depends entirely on what the factorisation is for.

    Measured on a 13824x4608 weight at rank 256, against the exact decomposition:

        niter=4  oversample=10     74 ms   +0.537%
        niter=10 oversample=128   209 ms   +0.060%
        niter=20 oversample=256   525 ms   +0.001%
        exact (float32)          3775 ms    reference
        exact (float64)         43474 ms    reference, and the original implementation
    """

    niter: int
    oversample: int


SEARCH_QUALITY = LowRankQuality(niter=4, oversample=10)
"""For a factorisation that is scored and thrown away.

Both the smoothing grid search and the iterations of the low-rank search build a branch only
to measure it. Nothing but the ranking survives, so half a percent of approximation error
costs nothing and the search runs dozens of times per module.
"""

FINAL_QUALITY = LowRankQuality(niter=20, oversample=256)
"""For the factorisation that ships.

This one is the model's quality, and it is built once per module rather than once per
candidate, so it is worth 450 ms more to land within a thousandth of a percent of the exact
answer. Before the randomized method was adopted this site did an exact float64 SVD, which
cost 43 seconds per module; this recovers that accuracy at a fraction of the price.
"""


class LowRankBranch(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 1.0,
        weight: torch.Tensor | None = None,
        quality: LowRankQuality = SEARCH_QUALITY,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.quality = quality
        # Build the factors where the weight already is. Built on the default device instead,
        # every branch would be initialised on the host and copied across, and then have both
        # of its factors overwritten by the decomposition -- during a search that builds one
        # branch per candidate, that copy was a quarter of the whole pass.
        factory = {"device": weight.device, "dtype": weight.dtype} if weight is not None else {}
        if rank == 0:
            self.a, self.b = None, None
        elif rank < 0:
            self.a = nn.Linear(in_features, out_features, bias=False, **factory)
            self.b = nn.Identity()
        else:
            self.a = nn.Linear(in_features, rank, bias=False, **factory)
            self.b = nn.Linear(rank, out_features, bias=False, **factory)
        self.reset_parameters(weight)

    @torch.no_grad()
    def reset_parameters(self, weight: torch.Tensor | None = None, quality: LowRankQuality | None = None) -> None:
        if weight is None:
            if self.rank < 0:
                nn.init.zeros_(self.a.weight)
            elif self.rank > 0:
                nn.init.kaiming_uniform_(self.a.weight)
                nn.init.zeros_(self.b.weight)
            return
        if weight.ndim >= 2:
            assert weight.shape[2:].numel() == 1, "LinearLoRAHook only supports 2D input tensor"
        weight = weight.view(weight.shape[0], -1)
        device, dtype = weight.device, weight.dtype
        # Only a branch built without a weight, or refactorised from one somewhere else, still
        # has to travel; one built alongside its weight is already in place. A rank of zero
        # has no factors at all, and nothing to move.
        held = next(self.parameters(), None)
        if held is not None and (held.device != device or held.dtype != dtype):
            self.to(device=device, dtype=dtype)
        out_features, in_features = weight.shape
        assert self.in_features == in_features, "Input features size mismatch"
        assert self.out_features == out_features, "Output features size mismatch"
        if self.rank < 0:
            self.a.weight.data.copy_(weight)
        elif self.rank > 0:
            quality = quality or self.quality
            # Sampling more directions than the matrix has is meaningless and would fail.
            q = min(self.rank + quality.oversample, min(weight.shape))
            u, s, v = torch.svd_lowrank(weight.to(lowrank_working_dtype()), q=q, niter=quality.niter)
            # tensor: [oc, ic], u: [oc, q], s: [q], v: [ic, q]
            # us: [oc, rank], vh: [rank, ic]
            us = u[:, : self.rank] * s[: self.rank]
            vh = v[:, : self.rank].t()
            assert not us.isnan().any(), "NaN in U * S"
            assert not vh.isnan().any(), "NaN in V^T"
            assert not us.isinf().any(), "Inf in U * S"
            assert not vh.isinf().any(), "Inf in V^T"
            self.a.weight.data.copy_(vh.to(dtype))
            self.b.weight.data.copy_(us.to(dtype))

    def get_effective_weight(self) -> torch.Tensor | None:
        if self.rank == 0:
            return None
        elif self.rank < 0:
            return self.a.weight
        else:
            return self.b.weight @ self.a.weight

    def forward(self, input: torch.Tensor) -> torch.Tensor | None:
        if self.a is None:
            return None
        else:
            if input.ndim <= 3:
                return self.alpha * self.b(self.a(input))
            else:
                assert input.ndim == 4
                assert input.shape[-1] != self.in_features
                assert input.shape[1] == self.in_features
                # [B, C, H, W] -> [B, H, W, C] -> [B, H * W, C]
                B, C, H, W = input.shape
                input = input.permute(0, 2, 3, 1).reshape(B, H * W, C)
                output = self.alpha * self.b(self.a(input))
                # [B, H * W, C] -> [B, H, W, C] -> [B, C, H, W]
                output = output.reshape(B, H, W, -1).permute(0, 3, 1, 2)
                return output

    def as_hook(
        self,
        input_packager: BaseInputPackager | None = None,
        output_packager: BaseOutputPackager | None = None,
    ) -> AccumBranchHook:
        """Wrap the module as a branch hook.

        Args:
            input_packager (`BaseInputPackager` or `None`, *optional*, defaults to `None`):
                Input packager.
            output_packager (`BaseOutputPackager` or `None`, *optional*, defaults to `None`):
                Output packager.
        Returns:
            `AccumBranchHook`:
                The branch hook.
        """
        return AccumBranchHook(self, input_packager=input_packager, output_packager=output_packager)
