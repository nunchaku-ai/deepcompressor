# -*- coding: utf-8 -*-
"""The block Hadamard rotation at the quantization boundary: algebra, plumbing, rebuild contract.

Phase 0 of ``docs/rotation_mrgptq_plan.md``. Everything here runs on the CPU. The identities are
checked in float64 against a dense ``kron(I, M)`` reference, the Hessian GPTQ builds from the
rotated cache is checked against ``M^T H M``, a rebuild through the runtime applier is checked
bit for bit against the calibrated module, and the ordering of the three input hooks -- smoothing,
rotation, low-rank branch -- is checked in every order they can be installed.
"""

import types
import unittest

import torch
import torch.nn as nn

from deepcompressor.calib.rotate import (
    BlockHadamard,
    BlockHadamardHook,
    block_hadamard_matrix,
    fold_block_hadamard,
    hadamard_in_channels,
    hook_block_hadamard,
    settle_input_hook_order,
)
from deepcompressor.calib.smooth import ActivationSmoother
from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.nn.probe import describe_hooks
from deepcompressor.utils.math import HadamardMatrix, hardmard_transform


def _dense_reference(in_features: int, matrix: torch.Tensor) -> torch.Tensor:
    """``kron(I_{n/G}, M)``: the whole-width matrix the block transform is equivalent to."""
    return torch.kron(torch.eye(in_features // matrix.shape[0], dtype=matrix.dtype), matrix)


class BlockHadamardAlgebraTest(unittest.TestCase):
    def _check_identity(self, in_features: int, group_size: int, signs=None):
        torch.manual_seed(0)
        module = nn.Linear(in_features, 5, dtype=torch.float64)
        x = torch.randn(7, in_features, dtype=torch.float64)
        expected = module(x)
        matrix = block_hadamard_matrix(group_size, signs)
        # orthogonal
        self.assertTrue(torch.allclose(matrix @ matrix.T, torch.eye(group_size, dtype=torch.float64), atol=1e-12))
        fold_block_hadamard(module, matrix)
        hook = hook_block_hadamard(module, matrix)
        self.assertIsInstance(hook, BlockHadamardHook)
        self.assertTrue(torch.allclose(module(x), expected, atol=1e-12))
        dense = _dense_reference(in_features, matrix)
        self.assertTrue(torch.allclose(BlockHadamard(matrix).matrix.double(), matrix.float().double()))
        rotated_x = (x.view(-1, group_size) @ matrix).view_as(x)
        self.assertTrue(torch.allclose(rotated_x, x @ dense, atol=1e-12))
        self.assertTrue(torch.allclose(torch.nn.functional.linear(rotated_x, module.weight, module.bias), expected, atol=1e-12))

    def test_identity_power_of_two_group(self):
        self._check_identity(in_features=256, group_size=64)

    def test_identity_kronecker_group(self):
        # G = 12 * 8 exercises HadamardMatrix.get_lhs, the non-power-of-two branch
        self._check_identity(in_features=96 * 3, group_size=96)

    def test_identity_with_random_signs(self):
        signs = torch.randint(0, 2, (64,)) * 2 - 1
        self._check_identity(in_features=128, group_size=64, signs=signs.to(torch.int8))

    def test_bad_signs_are_refused(self):
        with self.assertRaises(ValueError):
            block_hadamard_matrix(8, torch.zeros(8))
        with self.assertRaises(ValueError):
            block_hadamard_matrix(8, torch.ones(4))

    def test_full_width_group_matches_existing_hadamard_path(self):
        """With G = in_features the block rotation is the existing whole-width transform."""
        torch.manual_seed(1)
        n = 96  # Kronecker: 12 * 8
        a = nn.Linear(n, 4, dtype=torch.float64)
        b = nn.Linear(n, 4, dtype=torch.float64)
        b.load_state_dict(a.state_dict())
        hadamard_in_channels([a])  # existing path: fold + HadamardTransformHook
        matrix = block_hadamard_matrix(n)
        fold_block_hadamard(b, matrix)
        self.assertTrue(torch.allclose(a.weight, b.weight, atol=1e-12))
        x = torch.randn(3, n, dtype=torch.float64)
        rhs, lhs, k = HadamardMatrix.get(n, scale=True, dtype=torch.float64)
        self.assertTrue(torch.allclose(hardmard_transform(x, rhs, lhs, k, scaled=True), x @ matrix, atol=1e-12))

    def test_hessian_is_rotated_hessian(self):
        """Inputs cached after the hook are R x, so the plain Hessian of the cache is M^T H M."""
        torch.manual_seed(2)
        n, group_size = 128, 32
        module = nn.Linear(n, 3, dtype=torch.float64)
        matrix = block_hadamard_matrix(group_size)
        fold_block_hadamard(module, matrix)
        hook_block_hadamard(module, matrix)
        x = torch.randn(50, n, dtype=torch.float64)
        seen: list[torch.Tensor] = []
        handle = module.register_forward_pre_hook(lambda mod, args: seen.append(args[0].clone()))
        module(x)
        handle.remove()
        cached = seen[0]
        hessian_from_cache = cached.T @ cached
        dense = _dense_reference(n, matrix)
        self.assertTrue(torch.allclose(hessian_from_cache, dense.T @ (x.T @ x) @ dense, atol=1e-10))

    def test_hook_moves_with_residency(self):
        from deepcompressor.nn.residency import iter_hook_owned_modules

        module = nn.Linear(64, 2)
        hook_block_hadamard(module, block_hadamard_matrix(32))
        owned = list(iter_hook_owned_modules(module))
        self.assertEqual(len(owned), 1)
        self.assertIsInstance(owned[0], BlockHadamard)


class InputHookOrderTest(unittest.TestCase):
    """smoother -> rotation -> branch, in whatever order the three are installed."""

    def _run(self, order: tuple[str, ...]) -> torch.Tensor:
        torch.manual_seed(3)
        n, group_size = 64, 16
        module = nn.Linear(n, 4)
        scale = torch.rand(n) + 0.5
        matrix = block_hadamard_matrix(group_size)
        branch = LowRankBranch(in_features=n, out_features=4, rank=2)
        for parameter in branch.parameters():
            nn.init.normal_(parameter)
        installers = {
            "smooth": lambda: (ActivationSmoother(scale, channels_dim=-1).as_hook().register(module), None)[1],
            "rotate": lambda: hook_block_hadamard(module, matrix),
            "branch": lambda: branch.as_hook().register(module),
        }
        for name in order:
            installers[name]()
            settle_input_hook_order(module)
        kinds = [info.kind for info in describe_hooks(module) if info.stage in ("pre", "pre+post")]
        self.assertEqual(kinds, ["activation smoother", "input rotation", "low-rank branch"], order)
        x = torch.randn(5, n)
        return module(x)

    def test_every_installation_order_computes_the_same(self):
        import itertools

        outputs = [self._run(order) for order in itertools.permutations(("smooth", "rotate", "branch"))]
        for other in outputs[1:]:
            self.assertTrue(torch.equal(outputs[0], other))

    def test_settled_order_is_the_intended_arithmetic(self):
        torch.manual_seed(4)
        n, group_size = 32, 8
        module = nn.Linear(n, 3)
        scale = torch.rand(n) + 0.5
        matrix = block_hadamard_matrix(group_size)
        branch = LowRankBranch(in_features=n, out_features=3, rank=2)
        for parameter in branch.parameters():
            nn.init.normal_(parameter)
        # install backwards on purpose
        branch.as_hook().register(module)
        hook_block_hadamard(module, matrix)
        ActivationSmoother(scale, channels_dim=-1).as_hook().register(module)
        settle_input_hook_order(module)
        x = torch.randn(6, n)
        rotated = BlockHadamard(matrix)(x / scale)
        expected = torch.nn.functional.linear(rotated, module.weight, module.bias) + branch(rotated)
        self.assertTrue(torch.allclose(module(x), expected, atol=1e-6))


class _Config:
    """The slice of DiffusionQuantConfig the diffusion-level rotation reads."""

    def __init__(self, includes, group_size=16, random=False, seed=0, wgts_skips=(), offload=False):
        rotation = types.SimpleNamespace(
            includes=list(includes),
            group_size=group_size,
            random=random,
            seed=seed,
            is_enabled=lambda: bool(includes),
            is_enabled_for=lambda key: key in includes,
        )
        self.wgts = types.SimpleNamespace(
            rotation=rotation,
            enabled_rotation=bool(includes),
            is_enabled_for=lambda key: key not in wgts_skips,
            enabled_low_rank=False,
        )
        self.enabled_wgts = True
        self.enabled_extra_wgts = False
        self.enabled_ipts = False
        self.calib = types.SimpleNamespace(offload_layers=offload, apply_on_device=True)


def _pixart():
    from test_diffusion_grouping import _build_struct
    from test_diffusion_struct_construction import _build_pixart

    return _build_struct(_build_pixart)


class DiffusionRotationStageTest(unittest.TestCase):
    """plan -> rotate -> save -> rebuild, on a tiny PixArt through the real structs."""

    def _run_block(self, struct, x, encoder_hidden_states, timestep):
        block = struct.block_structs[0].module
        return block(x, encoder_hidden_states=encoder_hidden_states, timestep=timestep)

    def test_plan_names_only_the_included_keys(self):
        from deepcompressor.app.diffusion.quant.rotate import plan_diffusion_weight_rotation

        struct = _pixart()
        records = plan_diffusion_weight_rotation(struct, _Config(["ffn_down_proj"], group_size=8))
        self.assertEqual(sorted(records), ["transformer_blocks.0.ff.net.2"])
        self.assertEqual(records["transformer_blocks.0.ff.net.2"], {"kind": "hadamard", "group_size": 8, "signs": None})

    def test_plan_refuses_a_group_size_that_does_not_divide(self):
        from deepcompressor.app.diffusion.quant.rotate import plan_diffusion_weight_rotation

        struct = _pixart()
        with self.assertRaises(ValueError):
            plan_diffusion_weight_rotation(struct, _Config(["ffn_down_proj"], group_size=48))

    def test_plan_refuses_a_partly_included_shared_group(self):
        from deepcompressor.app.diffusion.quant.rotate import plan_diffusion_weight_rotation
        from test_diffusion_grouping import _build_struct
        from test_diffusion_struct_construction import _build_flux

        # Flux's single-stream block: attn q/k/v and the feed-forward up projection read one
        # tensor. Including the feed-forward key alone would rotate the cache one member reads
        # and leave the others in the old basis.
        struct = _build_struct(_build_flux)
        with self.assertRaises(ValueError) as caught:
            plan_diffusion_weight_rotation(struct, _Config(["ffn_up_proj"], group_size=8))
        self.assertIn("reads one input tensor", str(caught.exception))
        # both keys together is a whole group and passes
        records = plan_diffusion_weight_rotation(struct, _Config(["ffn_up_proj", "attn_qkv_proj"], group_size=8))
        self.assertTrue(any(name.endswith("proj_mlp") for name in records))

    def test_plan_that_matches_nothing_is_an_error(self):
        from deepcompressor.app.diffusion.quant.rotate import plan_diffusion_weight_rotation

        struct = _pixart()
        with self.assertRaises(ValueError) as caught:
            plan_diffusion_weight_rotation(struct, _Config(["up_ffn_down_proj"], group_size=8))
        self.assertIn("touches nothing", str(caught.exception))

    def test_random_signs_are_recorded_and_reproducible(self):
        from deepcompressor.app.diffusion.quant.rotate import plan_diffusion_weight_rotation

        struct = _pixart()
        a = plan_diffusion_weight_rotation(struct, _Config(["ffn_down_proj"], group_size=8, random=True, seed=1))
        b = plan_diffusion_weight_rotation(struct, _Config(["ffn_down_proj"], group_size=8, random=True, seed=1))
        c = plan_diffusion_weight_rotation(struct, _Config(["ffn_down_proj"], group_size=8, random=True, seed=2))
        name = "transformer_blocks.0.ff.net.2"
        self.assertEqual(a[name]["signs"].dtype, torch.int8)
        self.assertTrue(torch.equal(a[name]["signs"], b[name]["signs"]))
        self.assertFalse(torch.equal(a[name]["signs"], c[name]["signs"]))

    @torch.inference_mode()
    def test_rotate_then_rebuild_is_bit_exact(self):
        from deepcompressor.app.diffusion.quant.rotate import (
            apply_diffusion_rotation_runtime,
            find_block_hadamard_hook,
            plan_diffusion_weight_rotation,
            rotate_diffusion_weights,
        )

        torch.manual_seed(5)
        config = _Config(["ffn_down_proj"], group_size=8, random=True, seed=3)
        calibrated = _pixart()
        block = calibrated.block_structs[0].module
        x = torch.randn(2, 16, 16)
        enc = torch.randn(2, 4, 16)
        timestep = torch.randn(2, 6 * 16)
        before = block(x, encoder_hidden_states=enc, timestep=timestep)
        records = plan_diffusion_weight_rotation(calibrated, config)
        rotate_diffusion_weights(calibrated, config, records)
        target = calibrated.module.get_submodule("transformer_blocks.0.ff.net.2")
        self.assertIsNotNone(find_block_hadamard_hook(target))
        after = block(x, encoder_hidden_states=enc, timestep=timestep)
        self.assertTrue(torch.allclose(before, after, atol=1e-4))  # W M and x M in float32
        # a second application in the same process is a no-op: no double fold
        weight_once = target.weight.clone()
        rotate_diffusion_weights(calibrated, config, records)
        self.assertTrue(torch.equal(target.weight, weight_once))
        self.assertEqual(sum(isinstance(h, BlockHadamardHook) for h in target._forward_pre_hooks.values()), 1)

        # rebuild: fresh model + saved weights + records through the runtime applier alone
        saved = {key: value.clone() for key, value in calibrated.module.state_dict().items()}
        saved_records = {name: dict(record) for name, record in records.items()}
        rebuilt = _pixart()
        rebuilt.module.load_state_dict(saved)
        apply_diffusion_rotation_runtime(rebuilt, config, saved_records)
        rebuilt_target = rebuilt.module.get_submodule("transformer_blocks.0.ff.net.2")
        self.assertTrue(torch.equal(rebuilt_target.weight, target.weight))
        rebuilt_out = rebuilt.block_structs[0].module(x, encoder_hidden_states=enc, timestep=timestep)
        self.assertTrue(torch.equal(rebuilt_out, after))

    def test_records_for_a_missing_module_are_an_error(self):
        from deepcompressor.app.diffusion.quant.rotate import apply_diffusion_rotation_runtime

        struct = _pixart()
        with self.assertRaises(RuntimeError):
            apply_diffusion_rotation_runtime(
                struct, _Config(["ffn_down_proj"], group_size=8), {"nowhere.ff.net.2": {"group_size": 8, "signs": None}}
            )


class ConfigTest(unittest.TestCase):
    def _parse(self, *extra):
        from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig

        parser = DiffusionPtqRunConfig.get_parser()
        config, _ = parser.parse_args(
            [
                "examples/diffusion/configs/model/pixart-sigma.yaml",
                "examples/diffusion/configs/svdquant/__default__.yaml",
                *extra,
            ]
        )
        return config

    def test_int4_accepts_rotation_and_moves_every_cache_after_smooth(self):
        base = self._parse("examples/diffusion/configs/svdquant/int4.yaml", "examples/diffusion/configs/svdquant/gptq.yaml")
        rotated = self._parse(
            "examples/diffusion/configs/svdquant/int4.yaml",
            "examples/diffusion/configs/svdquant/gptq.yaml",
            "examples/diffusion/configs/svdquant/rotate-g64.yaml",
        )
        self.assertTrue(rotated.quant.wgts.enabled_rotation)
        self.assertEqual(rotated.quant.wgts.rotation.group_size, 64)
        self.assertEqual(
            rotated.quant.wgts.rotation.includes,
            ["down_ffn_down_proj", "ffn_down_proj", "mid_ffn_down_proj", "up_ffn_down_proj"],
        )
        self.assertEqual(base.cache.dirpath.smooth, rotated.cache.dirpath.smooth)
        self.assertEqual(base.cache.dirpath.rotate, "")
        self.assertIn("w.rot.g64", rotated.cache.dirpath.rotate)
        self.assertTrue(base.cache.dirpath.branch)
        self.assertNotEqual(base.cache.dirpath.branch, rotated.cache.dirpath.branch)
        self.assertIn("w.rot.g64", rotated.cache.dirpath.branch)
        self.assertTrue(rotated.cache.path.rotate.endswith("pixart-sigma.pt"))

    def test_nvfp4_refuses_rotation(self):
        with self.assertRaises(ValueError):
            self._parse(
                "examples/diffusion/configs/svdquant/nvfp4.yaml",
                "examples/diffusion/configs/svdquant/gptq.yaml",
                "examples/diffusion/configs/svdquant/rotate-g64.yaml",
            )

    def test_mxfp4_accepts_rotation(self):
        config = self._parse(
            "examples/diffusion/configs/svdquant/mxfp4.yaml",
            "examples/diffusion/configs/svdquant/gptq.yaml",
            "examples/diffusion/configs/svdquant/rotate-g32.yaml",
        )
        self.assertEqual(config.quant.wgts.rotation.group_size, 32)


if __name__ == "__main__":
    unittest.main()
