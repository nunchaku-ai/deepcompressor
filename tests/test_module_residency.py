# -*- coding: utf-8 -*-
"""Moving a block means moving what its hooks own, not just what ``.to`` can see."""

import unittest

import torch
import torch.nn as nn

from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.nn.residency import (
    ModuleResidency,
    iter_hook_owned_modules,
    module_device,
    move_module,
)

CUDA = torch.cuda.is_available()


def _block_with_branch(rank: int = 4, in_features: int = 16, out_features: int = 8) -> nn.Module:
    """A block whose linear carries a low-rank branch the way quantization attaches one."""
    block = nn.Sequential(nn.Linear(in_features, out_features, bias=False))
    branch = LowRankBranch(in_features, out_features, rank=rank, weight=block[0].weight.data.clone())
    branch.as_hook().register(block[0])
    return block


class HookOwnedModulesTest(unittest.TestCase):
    def test_a_branch_attached_by_hook_is_found(self) -> None:
        block = _block_with_branch()
        owned = list(iter_hook_owned_modules(block))

        self.assertEqual(len(owned), 1)
        self.assertIsInstance(owned[0], LowRankBranch)

    def test_a_branch_is_not_a_child_module(self) -> None:
        # This is why moving a block needs more than `.to`, and also why the branch cannot
        # simply be registered as a child: that would add keys to the state dict.
        block = _block_with_branch()

        self.assertNotIn(LowRankBranch, [type(m) for m in block.modules()])
        self.assertEqual(list(block.state_dict()), ["0.weight"])

    def test_a_block_without_hooks_owns_nothing(self) -> None:
        self.assertEqual(list(iter_hook_owned_modules(nn.Linear(4, 4))), [])

    def test_each_owned_module_is_reported_once(self) -> None:
        # One branch shared by two linears, which is how a group's members share a branch.
        first, second = nn.Linear(8, 4, bias=False), nn.Linear(8, 4, bias=False)
        block = nn.Sequential(first, second)
        LowRankBranch(8, 4, rank=2).as_hook().register([first, second])

        self.assertEqual(len(list(iter_hook_owned_modules(block))), 1)


@unittest.skipUnless(CUDA, "needs a second device to move between")
class MoveModuleTest(unittest.TestCase):
    def test_plain_to_leaves_the_branch_behind(self) -> None:
        # The failure this module exists to prevent: the weights move, the branch does not.
        block = _block_with_branch()
        block.to("cuda")

        branch = next(iter_hook_owned_modules(block))
        self.assertEqual(module_device(block).type, "cuda")
        self.assertEqual(module_device(branch).type, "cpu")

    def test_move_module_takes_the_branch_along(self) -> None:
        block = _block_with_branch()
        move_module(block, "cuda")

        self.assertEqual(module_device(block).type, "cuda")
        self.assertEqual(module_device(next(iter_hook_owned_modules(block))).type, "cuda")

        move_module(block, "cpu")
        self.assertEqual(module_device(block).type, "cpu")
        self.assertEqual(module_device(next(iter_hook_owned_modules(block))).type, "cpu")

    def test_a_moved_block_still_runs(self) -> None:
        block = _block_with_branch()
        x = torch.randn(2, 16)
        with torch.inference_mode():
            expected = block(x)

        move_module(block, "cuda")
        with torch.inference_mode():
            got = block(x.to("cuda")).cpu()

        self.assertTrue(torch.allclose(expected, got, atol=1e-5))


@unittest.skipUnless(CUDA, "needs a second device to move between")
class ModuleResidencyTest(unittest.TestCase):
    def test_holding_brings_a_block_in_and_releasing_sends_it_back(self) -> None:
        residency = ModuleResidency("cuda")
        block = _block_with_branch()

        with residency.held(block):
            self.assertEqual(module_device(block).type, "cuda")
            self.assertEqual(module_device(next(iter_hook_owned_modules(block))).type, "cuda")
        self.assertEqual(module_device(block).type, "cpu")
        self.assertEqual(module_device(next(iter_hook_owned_modules(block))).type, "cpu")

    def test_what_the_visit_changed_survives_the_trip_back(self) -> None:
        # Quantization replaces the weight in place while the block is held; releasing must
        # bring the new weight home, not the one that went out.
        residency = ModuleResidency("cuda")
        block = _block_with_branch()

        with residency.held(block):
            block[0].weight.data = torch.zeros_like(block[0].weight.data)
        self.assertEqual(module_device(block).type, "cpu")
        self.assertTrue(torch.equal(block[0].weight.data, torch.zeros(8, 16)))

    def test_a_block_already_resident_is_left_where_it_is(self) -> None:
        residency = ModuleResidency("cuda")
        block = _block_with_branch()
        residency.acquire(block)

        with residency.held(block):
            pass
        self.assertEqual(module_device(block).type, "cuda", "the visit released a block it did not bring in")

        residency.release_all()
        self.assertEqual(module_device(block).type, "cpu")

    def test_streaming_runs_a_whole_model_one_block_at_a_time(self) -> None:
        residency = ModuleResidency("cuda")
        blocks = [_block_with_branch(in_features=16, out_features=16) for _ in range(3)]
        model = nn.Sequential(*blocks)
        resident: list[list[bool]] = []
        for block in blocks:
            block.register_forward_pre_hook(
                lambda *_, __=None: resident.append([module_device(other).type == "cuda" for other in blocks])
            )

        with residency.streaming(blocks), torch.inference_mode():
            model(torch.randn(2, 16, device="cuda"))

        # Each block saw itself resident and never more than itself.
        for index, snapshot in enumerate(resident):
            self.assertTrue(snapshot[index], f"block {index} ran while it was on the host")
            self.assertEqual(sum(snapshot), 1, f"block {index} ran with another block resident")
        self.assertTrue(all(module_device(block).type == "cpu" for block in blocks))

    def test_streaming_gives_the_same_answer_as_staying_resident(self) -> None:
        blocks = [_block_with_branch(in_features=16, out_features=16) for _ in range(3)]
        model = nn.Sequential(*blocks)
        x = torch.randn(2, 16)
        with torch.inference_mode():
            expected = model(x)

        with ModuleResidency("cuda").streaming(blocks), torch.inference_mode():
            got = model(x.to("cuda")).cpu()

        self.assertTrue(torch.allclose(expected, got, atol=1e-5))

    def test_streaming_leaves_a_pinned_block_alone(self) -> None:
        residency = ModuleResidency("cuda")
        blocks = [_block_with_branch(in_features=16, out_features=16) for _ in range(2)]
        residency.acquire(blocks[0])

        with residency.streaming(blocks), torch.inference_mode():
            nn.Sequential(*blocks)(torch.randn(2, 16, device="cuda"))
        self.assertEqual(module_device(blocks[0]).type, "cuda", "streaming evicted a pinned block")
        self.assertEqual(module_device(blocks[1]).type, "cpu")

    def test_a_module_already_on_the_device_is_returned_to_it(self) -> None:
        # The pre- and post-modules are put on the device once and every pass needs them
        # there, but a pass whose layers include one would hold and release it. Releasing to
        # a fixed host would strand it and the next pass would find it missing.
        residency = ModuleResidency("cuda")
        resident = _block_with_branch()
        move_module(resident, "cuda")

        with residency.held(resident):
            self.assertEqual(module_device(resident).type, "cuda")
        self.assertEqual(module_device(resident).type, "cuda", "a resident module was sent to the host")
        self.assertEqual(module_device(next(iter_hook_owned_modules(resident))).type, "cuda")

    def test_streaming_returns_each_module_where_it_found_it(self) -> None:
        residency = ModuleResidency("cuda")
        on_host = _block_with_branch(in_features=16, out_features=16)
        on_device = _block_with_branch(in_features=16, out_features=16)
        move_module(on_device, "cuda")

        with residency.streaming([on_host, on_device]), torch.inference_mode():
            nn.Sequential(on_host, on_device)(torch.randn(2, 16, device="cuda"))
        self.assertEqual(module_device(on_host).type, "cpu")
        self.assertEqual(module_device(on_device).type, "cuda", "streaming stranded a resident module")

    def test_disabled_residency_moves_nothing(self) -> None:
        residency = ModuleResidency("cuda", enabled=False)
        block = _block_with_branch()

        with residency.held(block):
            self.assertEqual(module_device(block).type, "cpu")

    def test_a_host_only_run_disables_itself(self) -> None:
        self.assertFalse(ModuleResidency("cpu").enabled)


if __name__ == "__main__":
    unittest.main()
