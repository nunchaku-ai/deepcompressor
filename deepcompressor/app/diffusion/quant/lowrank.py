# -*- coding: utf-8 -*-
"""Low-rank branch calibration tasks for diffusion models."""

import gc
import typing as tp
from dataclasses import dataclass

import torch
import torch.nn as nn

from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.nn.patch.linear import ShiftedLinear
from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import DistributedRuntime, get_distributed_runtime

from ..dist import execute_task_shards
from ..nn.grouping import iter_projection_groups
from tqdm import tqdm

from ..nn.struct import DiffusionBlockStruct, DiffusionModelStruct, DiffusionModuleStruct
from .config import DiffusionQuantConfig
from .file_cache import make_file_cache_dir, remove_file_cache_dir
from .lowrank_parallel import (
    choose_low_rank_parallel_axis,
    get_local_task_indexes,
    low_rank_parallel_axis_override,
    merge_branch_shards,
)
from .quantizer import DiffusionActivationQuantizer, DiffusionWeightQuantizer

__all__ = [
    "LowRankBranchTask",
    "apply_diffusion_branch_runtime",
    "apply_low_rank_branch_task",
    "build_low_rank_branch_tasks",
    "calibrate_low_rank_branch_task",
    "execute_low_rank_branch_tasks",
    "get_local_task_indexes",
    "merge_branch_shards",
]


@dataclass
class LowRankBranchTask:
    module_key: str
    module_name: str
    input_cache_name: str
    module_names: list[str]
    modules: list[nn.Linear | nn.Conv2d]
    eval_name: str
    eval_cache_name: str
    eval_module: nn.Module
    eval_kwargs: dict[str, tp.Any] | None
    channels_dim: int


def _is_linear_like(module: nn.Module) -> bool:
    return isinstance(module, (nn.Linear, ShiftedLinear))


def _unwrap_linear(module: nn.Module) -> nn.Linear:
    return module.linear if isinstance(module, ShiftedLinear) else module


def build_low_rank_branch_tasks(
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    config: DiffusionQuantConfig,
    layer_kwargs: dict[str, tp.Any] | None = None,
) -> list[LowRankBranchTask]:
    """Build one low-rank branch task per group of projections that share an input.

    The branch keeps a single ``a`` matrix per group, so the members must read the same
    tensor. Groups are not united across the children of a parallel block: one branch spanning
    an attention and a feed-forward would change the shape of the exported branches.
    """
    exclusive = config.wgts.low_rank.exclusive
    tasks: list[LowRankBranchTask] = []
    for group in iter_projection_groups(layer, layer_kwargs=layer_kwargs):
        for candidate in [group.take(index) for index in range(len(group))] if exclusive else [group]:
            module_key, module_name = candidate.key, candidate.name
            config_wgts = config.wgts
            if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
                config_wgts = config.extra_wgts
            quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
            if not (quantizer.is_enabled() and quantizer.is_enabled_low_rank()):
                continue
            modules = list(candidate.modules)
            if _is_linear_like(modules[0]):
                assert all(_is_linear_like(module) for module in modules)
                # The branch is fitted on the underlying weights; the shift is an input transform.
                modules = [_unwrap_linear(module) for module in modules]
            else:
                assert all(isinstance(module, nn.Conv2d) for module in modules)
                assert modules[0].weight.shape[2:].numel()
            tasks.append(
                LowRankBranchTask(
                    module_key=module_key,
                    module_name=module_name,
                    input_cache_name=candidate.input_cache_name,
                    module_names=list(candidate.module_names),
                    modules=modules,
                    eval_name=candidate.eval_name,
                    eval_cache_name=candidate.eval_cache_name,
                    eval_module=candidate.eval_module,
                    eval_kwargs=candidate.eval_kwargs,
                    channels_dim=candidate.channels_dim,
                )
            )
    return tasks


def calibrate_low_rank_branch_task(
    task: LowRankBranchTask,
    config: DiffusionQuantConfig,
    layer_cache: dict[str, IOTensorsCache] | None,
    *,
    sample_parallel: bool = False,
) -> dict[str, torch.Tensor]:
    config_wgts = config.wgts
    if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(task.module_key):
        config_wgts = config.extra_wgts
    quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=task.module_key)
    return quantizer.calibrate_low_rank(
        sample_parallel=sample_parallel,
        input_quantizer=DiffusionActivationQuantizer(config.ipts, key=task.module_key, channels_dim=task.channels_dim),
        modules=task.modules,
        inputs=layer_cache[task.input_cache_name].inputs if layer_cache else None,
        eval_inputs=layer_cache[task.eval_cache_name].inputs if layer_cache else None,
        eval_module=task.eval_module,
        eval_kwargs=task.eval_kwargs,
    ).state_dict()


def apply_low_rank_branch_task(
    task: LowRankBranchTask,
    config: DiffusionQuantConfig,
    branch_state_dict: dict[str, dict[str, torch.Tensor]],
    *,
    subtract: bool = True,
) -> None:
    """Attach a branch's hooks from its saved state.

    With ``subtract`` the branch residual is removed from the module weight, which is what
    calibration wants: the branch carries that part from now on. Without it only the hooks
    are installed -- the weight is already the subtracted one, because it came from a saved
    ``model.pt``.
    """
    module = task.modules[0]
    shared_branch = LowRankBranch(
        in_features=module.weight.shape[1],
        out_features=sum(m.weight.shape[0] for m in task.modules),
        rank=config.wgts.low_rank.rank,
    )
    shared_branch.to(device=module.weight.device, dtype=module.weight.dtype)
    shared_branch.load_state_dict(branch_state_dict[task.module_name])
    if len(task.modules) > 1:
        oc_idx = 0
        for module in task.modules:
            branch = LowRankBranch(
                in_features=module.weight.shape[1],
                out_features=module.weight.shape[0],
                rank=config.wgts.low_rank.rank,
            )
            branch.a = shared_branch.a
            branch.b.to(dtype=module.weight.dtype, device=module.weight.device)
            branch.b.weight.copy_(shared_branch.b.weight[oc_idx : oc_idx + module.weight.shape[0]])
            oc_idx += module.weight.shape[0]
            if subtract:
                module.weight.data.sub_(branch.get_effective_weight().view(module.weight.data.shape))
            branch.as_hook().register(module)
    else:
        if subtract:
            module.weight.data.sub_(shared_branch.get_effective_weight().view(module.weight.data.shape))
        shared_branch.as_hook().register(module)
    del shared_branch


@torch.inference_mode()
def apply_diffusion_branch_runtime(
    model: nn.Module | DiffusionModelStruct,
    config: DiffusionQuantConfig,
    branch_state_dict: dict[str, dict[str, torch.Tensor]],
) -> None:
    """Attach every low-rank branch hook from a saved state, leaving weights untouched.

    Half of the rebuild contract: a saved ``model.pt`` carries the weights with the branch
    residuals already subtracted, so attaching with subtraction would remove them twice.
    Rebuild = load the weight state dict + `apply_diffusion_smooth_runtime` +
    `apply_diffusion_rotation_runtime` + `apply_diffusion_branch_runtime`, in any order.
    """
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    for _, layer in tqdm(
        model.get_named_layers(skip_pre_modules=True, skip_post_modules=True).items(),
        desc="adding low-rank branches",
        leave=False,
        dynamic_ncols=True,
    ):
        tasks = build_low_rank_branch_tasks(layer, config, {})
        _assert_branches_are_covered(tasks, branch_state_dict, None)
        for task in tasks:
            apply_low_rank_branch_task(task, config, branch_state_dict, subtract=False)


def _num_eval_samples(layer_cache: dict[str, IOTensorsCache] | None, tasks: list["LowRankBranchTask"]) -> int:
    """How many calibration samples a branch search would evaluate over.

    Read from the cache the search will actually iterate, because the axis has to be chosen
    against the same count the split is later checked against.
    """
    if not layer_cache or not tasks:
        return 0
    cache = layer_cache.get(tasks[0].eval_cache_name)
    inputs = getattr(cache, "inputs", None)
    if inputs is None or not len(inputs):
        return 0
    return len(inputs.front().data)


def _assert_branches_are_covered(
    tasks: list["LowRankBranchTask"],
    branch_state_dict: dict[str, dict[str, torch.Tensor]],
    layer_cache: dict[str, IOTensorsCache] | None,
) -> None:
    """A loaded branch cache is taken to be complete; check that before relying on it.

    Loading branch settings takes the fast path, which applies them without collecting any
    activations. That is only valid while the cache covers every branch the model wants. A cache
    written against a different structure -- a graph transform that fused something differently,
    a model that has since gained a projection -- covers most of them, and the few it misses fall
    through to calibration with nothing to calibrate on. The failure that reaches the user is
    ``eval_inputs should not be None``, several frames away, which says nothing about a stale
    cache and sends them looking at the calibrator.
    """
    if layer_cache or not branch_state_dict:
        return
    uncovered = [task.module_name for task in tasks if task.module_name not in branch_state_dict]
    if not uncovered:
        return
    raise RuntimeError(
        f"the loaded low-rank branch cache does not cover {len(uncovered)} of {len(tasks)} branches "
        f"in this block -- {', '.join(uncovered[:6])}"
        f"{' and others' if len(uncovered) > 6 else ''}. It was written against a different model "
        "structure, and there are no activations to calibrate the rest from because loading a cache "
        "skips collecting them. Regenerate the branch cache for this configuration."
    )


def execute_low_rank_branch_tasks(
    tasks: list[LowRankBranchTask],
    config: DiffusionQuantConfig,
    branch_state_dict: dict[str, dict[str, torch.Tensor]],
    layer_cache: dict[str, IOTensorsCache] | None = None,
    *,
    task_parallel: bool = False,
    dist: DistributedRuntime | None = None,
) -> None:
    logger = tools.logging.getLogger(f"{__name__}.WeightQuantSVD")
    dist = dist or get_distributed_runtime(initialize=task_parallel)
    _assert_branches_are_covered(tasks, branch_state_dict, layer_cache)

    # Which axis divides this block. Handing out groups is the obvious one and is what happens
    # unless a single group is too large a share of the block for that to work -- on a block whose
    # feed-forward dominates it, three ranks finish early and wait for the fourth. Dividing the
    # calibration samples instead has every rank run every group, which is slower per group and
    # faster per block.
    axis = choose_low_rank_parallel_axis(
        task_parallel=task_parallel,
        world_size=dist.world_size,
        task_costs=[sum(module.weight.numel() for module in task.modules) for task in tasks],
        num_samples=_num_eval_samples(layer_cache, tasks),
        override=low_rank_parallel_axis_override(),
    )
    if axis == "sample" and tasks:
        logger.debug(
            "- dividing %d calibration samples over %d ranks; every rank calibrates all %d branches",
            _num_eval_samples(layer_cache, tasks),
            dist.world_size,
            len(tasks),
        )
        for task in tasks:
            if task.module_name not in branch_state_dict:
                branch_state_dict[task.module_name] = calibrate_low_rank_branch_task(
                    task, config, layer_cache, sample_parallel=True
                )
                gc.collect()
                torch.cuda.empty_cache()
            apply_low_rank_branch_task(task, config, branch_state_dict)
        return

    if not task_parallel or dist.world_size <= 1:
        for task in tasks:
            if task.module_name not in branch_state_dict:
                logger.debug("- Calibrating low-rank branch for %s", ", ".join(task.module_names))
                tools.logging.Formatter.indent_inc()
                branch_state_dict[task.module_name] = calibrate_low_rank_branch_task(task, config, layer_cache)
                tools.logging.Formatter.indent_dec()
                gc.collect()
                torch.cuda.empty_cache()
            logger.debug("  + Adding low-rank branches to %s", ", ".join(task.module_names))
            apply_low_rank_branch_task(task, config, branch_state_dict)
            gc.collect()
            torch.cuda.empty_cache()
        return

    pending_tasks = [task for task in tasks if task.module_name not in branch_state_dict]

    def calibrate(task: LowRankBranchTask) -> dict[str, torch.Tensor]:
        logger.debug("- Calibrating low-rank branch for %s", ", ".join(task.module_names))
        tools.logging.Formatter.indent_inc()
        try:
            return calibrate_low_rank_branch_task(task, config, layer_cache)
        finally:
            tools.logging.Formatter.indent_dec()
            gc.collect()
            torch.cuda.empty_cache()

    file_cache_dir = make_file_cache_dir(
        dist, env_var="DEEPCOMPRESSOR_LOWRANK_FILE_CACHE_DIR", prefix="lowrank-branch-"
    )
    try:
        branch_state_dict.update(
            execute_task_shards(
                pending_tasks,
                calibrate,
                key=lambda task: task.module_name,
                cost=lambda task: sum(module.weight.numel() for module in task.modules),
                runtime=dist,
                file_cache_dir=file_cache_dir,
            )
        )
        dist.barrier()
    finally:
        dist.barrier()
        if dist.is_main_process:
            remove_file_cache_dir(file_cache_dir)
        dist.barrier()

    for task in tasks:
        if task.module_name not in branch_state_dict:
            raise RuntimeError(f"Missing low-rank branch state for {task.module_name}")
        logger.debug("  + Adding low-rank branches to %s", ", ".join(task.module_names))
        apply_low_rank_branch_task(task, config, branch_state_dict)
        gc.collect()
        torch.cuda.empty_cache()
