# -*- coding: utf-8 -*-
"""Which of a block's modules get split by rows, and which are packed whole.

Packing modules onto ranks divides a block only as far as its largest module: that module is one
rank's serial work whatever the world size, so a block with a feed-forward half its weight is
bounded at about twice the serial time on any number of ranks. Splitting that module by output
rows removes the bound, and costs an exchange -- so it is worth doing for the modules that are
over a fair share and not for the ones under it.

The partition itself is what these check. It has to be a pure function of the cost list, because
every rank computes it independently and they would deadlock on the collectives if they disagreed.
"""

import unittest

# The measured shape of the blocks this was built for.
SINGLE_STREAM = [91.2, 45.6, 16.9, 13.8, 11.3]
DOUBLE_STREAM = [91.2, 91.2, 45.6, 45.6, 16.9, 16.9, 16.9, 13.8, 13.8, 13.8, 13.8, 13.8, 11.3, 11.3, 11.3]


def _partition(costs, world_size):
    """The same rule the block scheduler applies, kept here so the rule itself can be examined."""
    if world_size <= 1:
        return [], list(range(len(costs)))
    fair_share = sum(costs) / world_size
    split = [index for index, cost in enumerate(costs) if cost > fair_share]
    packed = [index for index in range(len(costs)) if index not in set(split)]
    return split, packed


class PartitionTest(unittest.TestCase):
    def test_the_modules_over_a_fair_share_are_split(self) -> None:
        """179 of weight over four ranks is a 44.7 share, and two modules are over it.

        The feed-forward's first projection at 91.2 is the obvious one. Its second at 45.6 clears
        the share too, narrowly -- and splitting it is right for the same reason: whichever rank
        held it whole would still be the last to finish.
        """
        split, packed = _partition(SINGLE_STREAM, 4)
        self.assertEqual(split, [0, 1])
        self.assertEqual(packed, [2, 3, 4])

    def test_a_block_that_divides_is_left_alone(self) -> None:
        """427 over four ranks is a 107 share, and nothing reaches it, so nothing is split."""
        split, _ = _partition(DOUBLE_STREAM, 4)
        self.assertEqual(split, [], "a block that packs well should not pay for an exchange")

    def test_every_module_is_accounted_for_exactly_once(self) -> None:
        for costs in (SINGLE_STREAM, DOUBLE_STREAM):
            for world_size in (1, 2, 3, 4, 8):
                split, packed = _partition(costs, world_size)
                self.assertEqual(
                    sorted(split + packed), list(range(len(costs))), f"costs={len(costs)} world={world_size}"
                )
                self.assertFalse(set(split) & set(packed), "a module was both split and packed")

    def test_one_rank_splits_nothing(self) -> None:
        self.assertEqual(_partition(SINGLE_STREAM, 1)[0], [])

    def test_more_ranks_make_more_modules_worth_splitting(self) -> None:
        """The share shrinks as ranks are added, so more modules stop fitting inside it."""
        counts = [len(_partition(DOUBLE_STREAM, world)[0]) for world in (2, 4, 8, 16)]
        self.assertEqual(counts, sorted(counts), f"not monotonic: {counts}")
        self.assertGreater(counts[-1], counts[0])

    def test_equal_costs_are_never_split(self) -> None:
        """Nothing exceeds the mean when everything equals it, and packing is already perfect."""
        self.assertEqual(_partition([10.0] * 8, 4)[0], [])

    def test_a_single_module_block_is_split_rather_than_left_to_one_rank(self) -> None:
        """The extreme case of the same problem: one module is the whole block."""
        split, packed = _partition([50.0], 4)
        self.assertEqual((split, packed), ([0], []))


class BoundTest(unittest.TestCase):
    """What the partition buys, stated as the numbers that motivated it."""

    @staticmethod
    def _bound(costs, world_size):
        """Speedup achievable by packing alone: the total over the largest single item."""
        return sum(costs) / max(costs)

    def test_packing_alone_is_bounded_well_below_the_rank_count(self) -> None:
        self.assertLess(self._bound(SINGLE_STREAM, 4), 2.0)

    def test_the_block_that_is_left_alone_does_not_need_help(self) -> None:
        self.assertGreater(self._bound(DOUBLE_STREAM, 4), 4.0)


if __name__ == "__main__":
    unittest.main()
