# -*- coding: utf-8 -*-
"""Low-rank branch calibration tasks for diffusion models."""

from dataclasses import dataclass
import gc
import typing as tp

import torch
import torch.nn as nn

from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.nn.patch.linear import ShiftedLinear
from deepcompressor.nn.patch.lowrank import LowRankBranch
from deepcompressor.utils import tools
from deepcompressor.utils.distributed import DistributedRuntime, get_distributed_runtime

from ..dist import execute_task_shards
from ..nn.struct import (
    DiffusionAttentionStruct,
    DiffusionBlockStruct,
    DiffusionModuleStruct,
)
from .config import DiffusionQuantConfig
from .file_cache import make_file_cache_dir, remove_file_cache_dir
from .lowrank_parallel import get_local_task_indexes, merge_branch_shards
from .quantizer import DiffusionActivationQuantizer, DiffusionWeightQuantizer
from .utils import get_input_cache_name, wrap_joint_attn

__all__ = [
    "LowRankBranchTask",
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
    """Build low-rank branch tasks using the existing grouping semantics."""
    layer_kwargs = layer_kwargs or {}
    tasks: list[LowRankBranchTask] = []

    for module_key, module_name, module, parent, field_name in layer.named_key_modules():
        modules, module_names = [module], [module_name]
        if not config.wgts.low_rank.exclusive:
            if field_name.endswith(("q_proj", "k_proj", "v_proj")):
                assert isinstance(parent, DiffusionAttentionStruct)
                if parent.is_self_attn():
                    if field_name == "q_proj":
                        modules, module_names = parent.qkv_proj, parent.qkv_proj_names
                    else:
                        continue
                elif parent.is_cross_attn():
                    if parent.has_separate_kv_group():
                        if field_name == "q_proj":
                            pass
                        elif field_name == "k_proj":
                            modules = [parent.k_proj, parent.v_proj]
                            module_names = [parent.k_proj_name, parent.v_proj_name]
                        elif field_name == "v_proj":
                            continue
                        else:
                            continue
                    else:
                        if field_name == "add_k_proj":
                            modules.append(parent.add_v_proj)
                            module_names.append(parent.add_v_proj_name)
                        elif field_name != "q_proj":
                            continue
                else:
                    assert parent.is_joint_attn()
                    if field_name == "q_proj":
                        if len(parent.qkv_proj) == 0:
                            pass
                        else:
                            modules, module_names = parent.qkv_proj, parent.qkv_proj_names
                    elif field_name == "add_k_proj" or field_name == "internal_add_k_proj":
                        modules, module_names = parent.add_qkv_proj, parent.add_qkv_proj_names
                    elif field_name == "k_proj":
                        if len(parent.qkv_proj) == 0 and parent.k_proj is not None and parent.v_proj is not None:
                            modules = [parent.k_proj, parent.v_proj]
                            module_names = [parent.k_proj_name, parent.v_proj_name]
                        else:
                            continue
                    elif field_name == "v_proj":
                        continue
                    else:
                        continue
        if field_name.endswith(("q_proj", "k_proj")):
            assert isinstance(parent, DiffusionAttentionStruct)
            if parent.processor_owned_projections:
                eval_module, eval_name, eval_kwargs = module, module_name, None
            elif parent.parent.parallel and parent.idx == 0:
                eval_module = parent.parent.module
                eval_name = parent.parent.name
                eval_kwargs = layer_kwargs
            else:
                eval_module = parent.module
                eval_name = parent.name
                eval_kwargs = parent.filter_kwargs(layer_kwargs)
            if (
                parent.is_joint_attn()
                and "add_" in field_name
                and not parent.processor_owned_projections
            ):
                eval_module = wrap_joint_attn(eval_module, indexes=1)
        else:
            eval_module, eval_name, eval_kwargs = module, module_name, None

        if _is_linear_like(modules[0]):
            assert all(_is_linear_like(m) for m in modules)
            modules = [_unwrap_linear(m) for m in modules]
            module = _unwrap_linear(module)
            channels_dim = -1
        else:
            assert all(isinstance(m, nn.Conv2d) for m in modules)
            channels_dim = 1

        config_wgts = config.wgts
        if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(module_key):
            config_wgts = config.extra_wgts
        quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=module_key)
        if not (quantizer.is_enabled() and quantizer.is_enabled_low_rank()):
            continue
        if isinstance(module, nn.Conv2d):
            assert module.weight.shape[2:].numel()
        else:
            assert isinstance(module, nn.Linear)
        tasks.append(
            LowRankBranchTask(
                module_key=module_key,
                module_name=module_name,
                input_cache_name=get_input_cache_name(module_name, parent, field_name),
                module_names=module_names,
                modules=modules,
                eval_name=eval_name,
                eval_cache_name=get_input_cache_name(eval_name, parent, field_name),
                eval_module=eval_module,
                eval_kwargs=eval_kwargs,
                channels_dim=channels_dim,
            )
        )
    return tasks


def calibrate_low_rank_branch_task(
    task: LowRankBranchTask,
    config: DiffusionQuantConfig,
    layer_cache: dict[str, IOTensorsCache] | None,
) -> dict[str, torch.Tensor]:
    config_wgts = config.wgts
    if config.enabled_extra_wgts and config.extra_wgts.is_enabled_for(task.module_key):
        config_wgts = config.extra_wgts
    quantizer = DiffusionWeightQuantizer(config_wgts, develop_dtype=config.develop_dtype, key=task.module_key)
    return quantizer.calibrate_low_rank(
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
) -> None:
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
            module.weight.data.sub_(branch.get_effective_weight().view(module.weight.data.shape))
            branch.as_hook().register(module)
    else:
        module.weight.data.sub_(shared_branch.get_effective_weight().view(module.weight.data.shape))
        shared_branch.as_hook().register(module)
    del shared_branch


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
