# -*- coding: utf-8 -*-
"""The randomized decomposition does not need float64 to be as good."""

import os
import unittest
from unittest import mock

import torch

from deepcompressor.nn.patch.lowrank import LowRankBranch, lowrank_working_dtype

CUDA = torch.cuda.is_available()


def _relative_error(weight: torch.Tensor, branch: LowRankBranch) -> float:
    approx = branch.get_effective_weight().double()
    weight = weight.double()
    return (torch.linalg.matrix_norm(weight - approx) / torch.linalg.matrix_norm(weight)).item()


class WorkingDtypeTest(unittest.TestCase):
    def test_float32_by_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEEPCOMPRESSOR_LOWRANK_FLOAT64", None)
            self.assertIs(lowrank_working_dtype(), torch.float32)

    def test_float64_can_be_asked_for(self) -> None:
        with mock.patch.dict(os.environ, {"DEEPCOMPRESSOR_LOWRANK_FLOAT64": "1"}):
            self.assertIs(lowrank_working_dtype(), torch.float64)


class ApproximationQualityTest(unittest.TestCase):
    def _weight(self, out: int = 256, inn: int = 192) -> torch.Tensor:
        torch.manual_seed(20260808)
        # bfloat16 is what the branch is handed, and is why float64 buys nothing.
        base = torch.randn(out, inn)
        spread = torch.logspace(0, -2, min(out, inn))
        u, _s, v = torch.linalg.svd(base, full_matrices=False)
        return (u[:, : len(spread)] * spread) @ v[: len(spread)]

    def _branch(self, weight: torch.Tensor, rank: int, *, float64: bool) -> LowRankBranch:
        env = {"DEEPCOMPRESSOR_LOWRANK_FLOAT64": "1"} if float64 else {}
        with mock.patch.dict(os.environ, env, clear=False):
            if not float64:
                os.environ.pop("DEEPCOMPRESSOR_LOWRANK_FLOAT64", None)
            torch.manual_seed(7)
            return LowRankBranch(weight.shape[1], weight.shape[0], rank=rank, weight=weight.clone())

    def test_float32_matches_float64_on_a_bfloat16_weight(self) -> None:
        weight = self._weight().to(torch.bfloat16).float()
        for rank in (16, 32):
            with self.subTest(rank=rank):
                wide = _relative_error(weight, self._branch(weight, rank, float64=True))
                narrow = _relative_error(weight, self._branch(weight, rank, float64=False))
                self.assertLess(
                    abs(narrow / wide - 1),
                    0.01,
                    f"float32 error {narrow:.6f} strays from float64 {wide:.6f} by more than 1%",
                )

    def test_the_factorisation_is_still_a_good_one(self) -> None:
        # Guards against a change that is fast and consistent but simply wrong.
        weight = self._weight().to(torch.bfloat16).float()
        singular = torch.linalg.svdvals(weight.double())
        rank = 32
        optimal = (singular[rank:].pow(2).sum().sqrt() / singular.pow(2).sum().sqrt()).item()
        got = _relative_error(weight, self._branch(weight, rank, float64=False))
        self.assertLess(got, optimal * 1.1, f"error {got:.6f} is far from the best possible {optimal:.6f}")

    def test_a_rank_of_zero_has_nothing_to_factorise(self) -> None:
        # It has no factors, so the placement check has no parameter to ask about.
        branch = LowRankBranch(8, 4, rank=0, weight=torch.randn(4, 8))
        self.assertIsNone(branch.get_effective_weight())

    @unittest.skipUnless(torch.cuda.is_available(), "needs a device to build on")
    def test_the_factors_are_built_where_the_weight_is(self) -> None:
        # Building on the default device and copying across was a quarter of a smoothing pass.
        weight = torch.randn(64, 32, device="cuda")
        branch = LowRankBranch(32, 64, rank=8, weight=weight)
        self.assertTrue(all(p.device.type == "cuda" for p in branch.parameters()))

    def test_the_branch_reproduces_a_low_rank_weight_closely(self) -> None:
        torch.manual_seed(3)
        a = torch.randn(64, 8)
        weight = a @ torch.randn(8, 48)
        branch = self._branch(weight, 8, float64=False)
        self.assertLess(_relative_error(weight, branch), 1e-5)


if __name__ == "__main__":
    unittest.main()
