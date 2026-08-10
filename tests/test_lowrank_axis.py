# -*- coding: utf-8 -*-
"""Choosing the axis a low-rank calibration divides along.

The group axis is bounded by the largest group: it is one rank's serial work whatever the world
size. The sample axis divides evenly regardless. So the choice turns on one measurable thing --
whether the groups are divisible -- and these are the cases that decide it.
"""

import unittest

from deepcompressor.app.diffusion.quant.lowrank_parallel import (
    choose_low_rank_parallel_axis,
    get_local_low_rank_sample_ids,
)

# Measured from Boogu, which is what made this worth doing.
SINGLE_STREAM = [91.2, 45.6, 16.9, 13.8, 11.3]  # one group is half the block
DOUBLE_STREAM = [91.2, 91.2, 45.6, 45.6, 16.9, 16.9, 16.9, 13.8, 13.8, 13.8, 13.8, 13.8, 11.3, 11.3, 11.3]


def _choose(costs, world_size=4, num_samples=128, task_parallel=True, override=None):
    return choose_low_rank_parallel_axis(
        task_parallel=task_parallel,
        world_size=world_size,
        task_costs=costs,
        num_samples=num_samples,
        override=override,
    )


class AxisChoiceTest(unittest.TestCase):
    def test_a_block_with_one_dominant_group_takes_the_sample_axis(self) -> None:
        """179 of weight and a 91 group in it: four ranks can only ever reach 1.97x."""
        self.assertEqual(_choose(SINGLE_STREAM), "sample")

    def test_a_block_whose_groups_divide_keeps_the_task_axis(self) -> None:
        """427 spread over fifteen groups: the largest is under a quarter, so groups suffice."""
        self.assertEqual(_choose(DOUBLE_STREAM), "task")

    def test_the_same_block_can_change_axis_with_the_world_size(self) -> None:
        """The question is divisibility against *this* many ranks, not a property of the block."""
        self.assertEqual(_choose(DOUBLE_STREAM, world_size=2), "task")
        self.assertEqual(_choose(DOUBLE_STREAM, world_size=8), "sample")

    def test_one_rank_divides_nothing(self) -> None:
        self.assertEqual(_choose(SINGLE_STREAM, world_size=1), "task")

    def test_a_configuration_that_asked_for_no_division_gets_none(self) -> None:
        self.assertEqual(_choose(SINGLE_STREAM, task_parallel=False), "task")

    def test_too_few_samples_to_go_around_falls_back(self) -> None:
        """A rank with no samples would contribute nothing and still have to be waited for."""
        self.assertEqual(_choose(SINGLE_STREAM, world_size=8, num_samples=4), "task")

    def test_no_groups_at_all_is_not_a_reason_to_switch(self) -> None:
        self.assertEqual(_choose([]), "task")

    def test_the_axis_can_be_named_outright(self) -> None:
        self.assertEqual(_choose(DOUBLE_STREAM, override="sample"), "sample")
        self.assertEqual(_choose(SINGLE_STREAM, override="task"), "task")

    def test_an_override_cannot_invent_an_axis(self) -> None:
        with self.assertRaises(ValueError):
            _choose(SINGLE_STREAM, override="candidate")


class SampleSplitTest(unittest.TestCase):
    def test_every_sample_is_evaluated_exactly_once(self) -> None:
        for world_size in (1, 2, 3, 4, 7):
            covered = [i for rank in range(world_size) for i in get_local_low_rank_sample_ids(128, rank, world_size)]
            self.assertEqual(sorted(covered), list(range(128)), f"world_size={world_size}")

    def test_the_split_is_as_even_as_it_can_be(self) -> None:
        sizes = [len(get_local_low_rank_sample_ids(128, rank, 5)) for rank in range(5)]
        self.assertLessEqual(max(sizes) - min(sizes), 1, sizes)

    def test_one_rank_takes_everything(self) -> None:
        self.assertEqual(get_local_low_rank_sample_ids(8, 0, 1), list(range(8)))

    def test_a_remainder_goes_to_the_earlier_ranks(self) -> None:
        """Deterministic, because every rank works out its own share without asking."""
        self.assertEqual(get_local_low_rank_sample_ids(5, 0, 3), [0, 1])
        self.assertEqual(get_local_low_rank_sample_ids(5, 1, 3), [2, 3])
        self.assertEqual(get_local_low_rank_sample_ids(5, 2, 3), [4])


if __name__ == "__main__":
    unittest.main()
