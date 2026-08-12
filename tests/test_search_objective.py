# -*- coding: utf-8 -*-
"""An error is a magnitude. Raising a signed difference to a power is not one.

``degree`` is a configuration field, and only the default value hides this: at ``degree=2`` the
square of a signed number is already its magnitude squared. Every other value breaks differently
-- odd degrees let errors of opposite sign cancel, so a candidate can report a negative total and
win every comparison; fractional degrees make the power of a negative base undefined, so every
candidate is NaN, every ``<`` against NaN is False, and the search silently keeps whichever
candidate it started with. ``examples/llm/configs/gptq.yaml`` ships ``degree: 2.4``.

These check the objective itself rather than a calibrator end-to-end: what must hold is that the
number the search ranks by is non-negative and grows with the error, whatever the degree.
"""

import unittest

import torch


def _objective(error: torch.Tensor, degree: float, *, absolute: bool) -> float:
    """The reduction the calibrators apply to a difference, with and without the magnitude.

    Written out here rather than driven through a calibrator because it is one line of the
    calibrator and the failure is entirely in that line -- a test that had to build a model to
    reach it would be testing the model.
    """
    e = error.clone().to(torch.float32)
    if absolute:
        e = e.abs_()
    return float(e.pow_(degree).sum())


class ObjectiveTest(unittest.TestCase):
    DEGREES = (1, 2, 2.4, 3)

    def setUp(self) -> None:
        torch.manual_seed(12)
        # A signed error with no particular bias, which is what a difference of two tensors is.
        self.error = torch.randn(4096)

    def test_the_objective_is_never_negative(self) -> None:
        for degree in self.DEGREES:
            with self.subTest(degree=degree):
                self.assertGreaterEqual(_objective(self.error, degree, absolute=True), 0.0)

    def test_the_objective_is_never_nan(self) -> None:
        """A fractional degree on a negative base is what produced a whole search of NaNs."""
        for degree in self.DEGREES:
            with self.subTest(degree=degree):
                value = _objective(self.error, degree, absolute=True)
                self.assertFalse(value != value, "NaN")

    def test_a_larger_error_scores_worse(self) -> None:
        """The property the search actually depends on, and the one cancellation destroys."""
        for degree in self.DEGREES:
            with self.subTest(degree=degree):
                small = _objective(self.error * 0.5, degree, absolute=True)
                large = _objective(self.error * 2.0, degree, absolute=True)
                self.assertLess(small, large)

    def test_without_the_magnitude_the_two_break_as_described(self) -> None:
        """What the bug looked like, so the fix is not mistaken for a no-op.

        Degree 2 is identical either way -- which is why this survived: every shipped diffusion
        recipe uses it.
        """
        self.assertAlmostEqual(
            _objective(self.error, 2, absolute=False), _objective(self.error, 2, absolute=True), places=3
        )
        signed_odd = _objective(self.error, 3, absolute=False)
        self.assertLess(signed_odd, _objective(self.error, 3, absolute=True), "cancellation")
        signed_fractional = _objective(self.error, 2.4, absolute=False)
        self.assertTrue(signed_fractional != signed_fractional, "a fractional degree should go NaN")

    def test_a_nan_objective_wins_every_comparison_it_should_lose(self) -> None:
        """Why NaN is worse than an exception here: it does not stop, it silently decides.

        The calibrators keep a best-so-far and take a candidate when ``error < best``. Against
        NaN that test is False for every candidate, so the first candidate is never displaced --
        a grid search that reports a result and searched nothing.
        """
        best, taken = float("nan"), []
        for candidate in (5.0, 4.0, 3.0):
            if candidate < best:
                best, _ = candidate, taken.append(candidate)
        self.assertEqual(taken, [], "nothing can beat NaN, so the search is a no-op")


if __name__ == "__main__":
    unittest.main()
