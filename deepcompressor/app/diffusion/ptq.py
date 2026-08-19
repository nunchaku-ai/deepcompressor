import gc
import json
import os
import pprint
import sys
import traceback

import torch
from diffusers import DiffusionPipeline

from deepcompressor.utils import tools
from deepcompressor.app.diffusion.config import (
    DiffusionPtqCacheConfig,
    DiffusionPtqRunConfig,
    DiffusionQuantCacheConfig,
    DiffusionQuantConfig,
)
from deepcompressor.app.diffusion.dist import DistributedPtqContext, atomic_torch_save
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
from deepcompressor.app.diffusion.quant import (
    apply_diffusion_rotation_runtime,
    apply_diffusion_smooth_runtime,
    load_diffusion_weights_state_dict,
    plan_diffusion_weight_rotation,
    quantize_diffusion_activations,
    quantize_diffusion_weights,
    rotate_diffusion,
    rotate_diffusion_weights,
    smooth_diffusion,
)
from deepcompressor.app.diffusion.quant.memory import collect_activation_orig_weights
from deepcompressor.app.diffusion.quant.utils import report_unkeyed_modules
from deepcompressor.app.diffusion.pipeline_setup import PreparedDenoiser  # noqa: F401  re-export
from deepcompressor.app.diffusion.pipeline_setup import _build_device  # noqa: F401  re-export
from deepcompressor.app.diffusion.pipeline_setup import _place_around_blocks  # noqa: F401  re-export
from deepcompressor.app.diffusion.pipeline_setup import _place_denoiser  # noqa: F401  re-export
from deepcompressor.app.diffusion.pipeline_setup import apply_configured_graph_transforms  # noqa: F401  re-export
from deepcompressor.app.diffusion.pipeline_setup import declared_transformer_blocks  # noqa: F401  re-export
from deepcompressor.app.diffusion.pipeline_setup import prepare_denoiser
from deepcompressor.app.diffusion.pipeline_setup import prune_configured_graph_transform_sources  # noqa: F401
from deepcompressor.app.diffusion.pipeline_setup import release_unused_pipeline_components
from deepcompressor.app.diffusion.selectors import expand_selector_args
from deepcompressor.app.diffusion.stage_io import StageStore, build_stage_checkpoints
from deepcompressor.app.diffusion.stage_io import _link_cache_file  # noqa: F401  re-export
from deepcompressor.app.diffusion.text_encoder import quantize_text_encoders
from deepcompressor.nn.residency import iter_hook_owned_modules

__all__ = [
    "apply_configured_graph_transforms",
    "declared_transformer_blocks",
    "prune_configured_graph_transform_sources",
    "ptq",
]


def ptq(  # noqa: C901
    model: DiffusionModelStruct,
    config: DiffusionQuantConfig,
    cache: DiffusionPtqCacheConfig | None = None,
    load_dirpath: str = "",
    save_dirpath: str = "",
    copy_on_save: bool = False,
    save_model: bool = False,
    cache_read_only: bool = False,
    dist: DistributedPtqContext | None = None,
    probe_weights: dict[str, torch.Tensor] | None = None,
    resume_dirpath: str = "",
) -> DiffusionModelStruct:
    """Post-training quantization of a diffusion model.

    Args:
        model (`DiffusionModelStruct`):
            The diffusion model.
        config (`DiffusionQuantConfig`):
            The diffusion model post-training quantization configuration.
        cache (`DiffusionPtqCacheConfig`, *optional*, defaults to `None`):
            The diffusion model quantization cache path configuration.
        load_dirpath (`str`, *optional*, defaults to `""`):
            The directory path to load the quantization checkpoint.
        save_dirpath (`str`, *optional*, defaults to `""`):
            The directory path to save the quantization checkpoint.
        copy_on_save (`bool`, *optional*, defaults to `False`):
            Whether to copy the cache to the save directory.
        save_model (`bool`, *optional*, defaults to `False`):
            Whether to save the quantized model checkpoint.
        cache_read_only (`bool`, *optional*, defaults to `False`):
            Whether to use the shared cache only for loading.
        dist (`DistributedPtqContext` or `None`, *optional*, defaults to `None`):
            Shared distributed orchestration context.
        resume_dirpath (`str`, *optional*, defaults to `""`):
            Where each calibration pass leaves the blocks it finishes, so that a run interrupted
            part way through resumes instead of starting again. Empty keeps the old behaviour, in
            which a pass produces nothing until its last block.
        probe_weights (`dict[str, torch.Tensor]` or `None`, *optional*, defaults to `None`):
            A dictionary to fill with the weights as they stood just before quantization, for a
            probe to compare the quantized model against afterwards. Filled after smoothing,
            because smoothing is exact -- it moves scale between a module and the one before it
            and the model computes the same function -- so the weight quantizer's own error is
            the distance from the smoothed weight, not from the one the checkpoint shipped.

    Returns:
        `DiffusionModelStruct`:
            The quantized diffusion model.
    """
    logger = tools.logging.getLogger(__name__)
    dist = dist or DistributedPtqContext.create()
    if not isinstance(model, DiffusionModelStruct):
        model = DiffusionModelStruct.construct(model)
    assert isinstance(model, DiffusionModelStruct)
    load_device = next(model.module.parameters()).device

    report_unkeyed_modules(model, logger)

    quant_wgts = config.enabled_wgts
    quant_ipts = config.enabled_ipts
    quant_opts = config.enabled_opts
    quant_acts = quant_ipts or quant_opts
    quant = quant_wgts or quant_acts

    stage_checkpoints = build_stage_checkpoints(resume_dirpath, config, dist)
    if stage_checkpoints:
        logger.info("* Resumable: keeping finished blocks under %s", resume_dirpath)
    load_model_path, load_path, save_path = "", None, None
    if load_dirpath:
        load_path = DiffusionQuantCacheConfig(
            smooth=os.path.join(load_dirpath, "smooth.pt"),
            rotate=os.path.join(load_dirpath, "rotate.pt"),
            branch=os.path.join(load_dirpath, "branch.pt"),
            wgts=os.path.join(load_dirpath, "wgts.pt"),
            acts=os.path.join(load_dirpath, "acts.pt"),
        )
        load_model_path = os.path.join(load_dirpath, "model.pt")
        if dist.path_exists(load_model_path):
            if config.enabled_wgts and config.wgts.enabled_low_rank:
                if dist.path_exists(load_path.branch):
                    load_model = True
                else:
                    logger.warning(f"Model low-rank branch checkpoint {load_path.branch} does not exist")
                    load_model = False
            else:
                load_model = True
            if load_model:
                logger.info(f"* Loading model from {load_model_path}")
                save_dirpath = ""  # do not save the model if loading
        else:
            logger.warning(f"Model checkpoint {load_model_path} does not exist")
            load_model = False
    else:
        load_model = False
    if save_dirpath:
        os.makedirs(save_dirpath, exist_ok=True)
        save_path = DiffusionQuantCacheConfig(
            smooth=os.path.join(save_dirpath, "smooth.pt"),
            rotate=os.path.join(save_dirpath, "rotate.pt"),
            branch=os.path.join(save_dirpath, "branch.pt"),
            wgts=os.path.join(save_dirpath, "wgts.pt"),
            acts=os.path.join(save_dirpath, "acts.pt"),
        )
    else:
        save_model = False

    store = StageStore(
        load_path=load_path,
        cache=cache,
        save_path=save_path,
        save_dirpath=save_dirpath,
        copy_on_save=copy_on_save,
        cache_read_only=cache_read_only,
        checkpoints=stage_checkpoints,
    )

    if quant and config.enabled_rotation:
        logger.info("* Rotating model for quantization")
        tools.logging.Formatter.indent_inc()
        rotate_diffusion(model, config=config)
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()

    # region smooth quantization
    if quant and config.enabled_smooth:
        logger.info("* Smoothing model for quantization")
        tools.logging.Formatter.indent_inc()
        smooth_artifact = store.artifact("smooth scales", "smooth")
        load_from = smooth_artifact.resolve(dist)
        if load_from:
            logger.info(f"- Loading smooth scales from {load_from}")
            smooth_cache = torch.load(load_from, map_location=load_device)
            if load_model and probe_weights is None:
                # The checkpoint's weights are already smoothed; only the runtime half --
                # hooks and cache-key attributes -- is missing. Folding here would have to
                # be corrected by the later state-dict load, which is exactly the ordering
                # dependence the runtime application exists to remove.
                apply_diffusion_smooth_runtime(model, config, smooth_cache)
            else:
                # A probe's reference is the smoothed-but-unquantized weight, and the probe
                # keeps the smoothing hook running under it: reference = (W*s)(x/s) = Wx. That
                # weight exists nowhere on disk -- the checkpoint holds the quantized one -- so
                # it is produced by folding, exactly, and the state-dict load that follows
                # replaces it. Snapshotting the unfolded weight instead put every hooked module
                # off by its own scale and reported the largest scales as the most broken.
                smooth_diffusion(model, config, smooth_cache=smooth_cache)
        else:
            logger.info("- Generating smooth scales")
            smooth_num_samples = getattr(config.calib, "smooth_num_samples", -1)
            orig_num_samples = config.calib.num_samples
            if smooth_num_samples > 0 and (orig_num_samples < 0 or smooth_num_samples < orig_num_samples):
                logger.info(f"- Using {smooth_num_samples} samples for smooth calibration")
                config.calib.num_samples = smooth_num_samples
            try:
                smooth_cache = smooth_diffusion(model, config, checkpoint=store.checkpoint("smooth"))
            finally:
                config.calib.num_samples = orig_num_samples
            load_from = smooth_artifact.store(smooth_cache) or load_from
        smooth_artifact.publish(smooth_cache, load_from)
        del smooth_cache
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()
    # endregion
    # region block Hadamard rotation at the quantization boundary
    rotation_records = None
    if load_model and quant and (config.enabled_wgts and config.wgts.enabled_rotation) != dist.path_exists(
        load_path.rotate
    ):
        # A rotated checkpoint holds W M and is a different function without its hooks; an
        # unrotated one with hooks installed is wrong the other way. Neither is loadable.
        raise FileNotFoundError(
            f"{load_model_path} {'carries' if dist.path_exists(load_path.rotate) else 'has no'} rotate.pt but "
            f"quant.wgts.rotation is {'enabled' if config.wgts.enabled_rotation else 'not enabled'}; the "
            "checkpoint and the configuration disagree about the block rotation"
        )
    if quant and config.enabled_wgts and config.wgts.enabled_rotation:
        # Its own stage between smoothing and the weight passes -- not inside them -- so that
        # every reader of a weight after this point sees the rotated basis: the original-weight
        # snapshot below, the branch search, the range search, GPTQ, and the warm paths that
        # replay a cached branch onto the weight without visiting activations at all.
        logger.info("* Rotating weights at the quantization boundary")
        tools.logging.Formatter.indent_inc()
        rotate_artifact = store.artifact("rotation records", "rotate")
        rotate_load_from = rotate_artifact.resolve(dist)
        if rotate_load_from:
            logger.info(f"- Loading rotation records from {rotate_load_from}")
            rotation_records = torch.load(rotate_load_from, map_location="cpu")
        else:
            logger.info("- Planning rotation records")
            rotation_records = plan_diffusion_weight_rotation(model, config)
            rotate_load_from = rotate_artifact.store(rotation_records) or rotate_load_from
        if load_model and probe_weights is None:
            # The checkpoint's weights already hold W M; install the input half only.
            apply_diffusion_rotation_runtime(model, config, rotation_records)
        else:
            # Fold now, so that the snapshot below -- the probe's reference and the activation
            # calibration's original weights -- is the rotated weight, which is what the checkpoint
            # is a quantization of; the state-dict load that follows replaces it.
            rotate_diffusion_weights(model, config, rotation_records)
        rotate_artifact.publish(rotation_records, rotate_load_from)
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()
    # endregion
    # region collect original state dict
    if config.needs_acts_quantizer_cache:
        if load_path and dist.path_exists(load_path.acts):
            orig_state_dict = None
        elif cache and cache.path.acts and dist.path_exists(cache.path.acts):
            orig_state_dict = None
        else:
            orig_state_dict = collect_activation_orig_weights(model, dist=dist)
    else:
        orig_state_dict = None
    if probe_weights is not None:
        # Activation calibration releases its snapshot a layer at a time as it finishes with it,
        # and the probe runs at the end and needs all of it. A second dictionary over the same
        # tensors costs nothing and is not affected by that release.
        probe_weights.update(orig_state_dict if orig_state_dict else collect_activation_orig_weights(model, dist=dist))
    # endregion
    if load_model:
        logger.info(f"* Loading model checkpoint from {load_model_path}")
        load_diffusion_weights_state_dict(
            model,
            config,
            state_dict=torch.load(load_model_path, map_location=load_device),
            branch_state_dict=(
                torch.load(load_path.branch, map_location=load_device) if dist.path_exists(load_path.branch) else None
            ),
            rotation_state_dict=rotation_records,
        )
        gc.collect()
        torch.cuda.empty_cache()
    elif quant_wgts:
        logger.info("* Quantizing weights")
        tools.logging.Formatter.indent_inc()
        wgts_artifact = store.artifact("weight settings", "wgts")
        branch_artifact = store.artifact("branch settings", "branch")
        quantizer_state_dict = None
        quantizer_load_from = wgts_artifact.resolve(dist)
        if quantizer_load_from:
            logger.info(f"- Loading weight settings from {quantizer_load_from}")
            quantizer_state_dict = torch.load(quantizer_load_from, map_location=load_device)
        branch_state_dict = None
        branch_load_from = branch_artifact.resolve(dist)
        if branch_load_from:
            logger.info(f"- Loading branch settings from {branch_load_from}")
            branch_state_dict = torch.load(branch_load_from, map_location=load_device)
        if not quantizer_load_from:
            logger.info("- Generating weight settings")
        if not branch_load_from:
            logger.info("- Generating branch settings")
        branch_only = os.environ.get("DEEPCOMPRESSOR_PTQ_STAGE", "").lower() == "branch"
        quantizer_state_dict, branch_state_dict, scale_state_dict = quantize_diffusion_weights(
            model,
            config,
            quantizer_state_dict=quantizer_state_dict,
            branch_state_dict=branch_state_dict,
            return_with_scale_state_dict=bool(save_dirpath),
            branch_only=branch_only,
            dist=dist.runtime,
            checkpoints=store.checkpoints,
        )
        if not branch_only and not quantizer_load_from:
            quantizer_load_from = wgts_artifact.store(quantizer_state_dict) or quantizer_load_from
        if not branch_load_from:
            branch_load_from = branch_artifact.store(branch_state_dict) or branch_load_from
        wgts_artifact.publish(quantizer_state_dict, quantizer_load_from)
        branch_artifact.publish(branch_state_dict, branch_load_from)
        if save_model:
            logger.info(f"- Saving model to {save_dirpath}")
            atomic_torch_save(scale_state_dict, os.path.join(save_dirpath, "scale.pt"))
            atomic_torch_save(model.module.state_dict(), os.path.join(save_dirpath, "model.pt"))
        del quantizer_state_dict, branch_state_dict, scale_state_dict
        tools.logging.Formatter.indent_dec()
        gc.collect()
        torch.cuda.empty_cache()
    if quant_acts:
        logger.info("  * Quantizing activations")
        tools.logging.Formatter.indent_inc()
        if config.needs_acts_quantizer_cache:
            acts_artifact = store.artifact("activation settings", "acts", publish_noun="activation quantizer settings")
            load_from = acts_artifact.resolve(dist)
            if load_from:
                logger.info(f"- Loading activation settings from {load_from}")
                quantizer_state_dict = torch.load(load_from, map_location=load_device)
                quantize_diffusion_activations(
                    model, config, quantizer_state_dict=quantizer_state_dict, orig_state_dict=orig_state_dict
                )
            else:
                logger.info("- Generating activation settings")
                quantizer_state_dict = quantize_diffusion_activations(model, config, orig_state_dict=orig_state_dict)
                if quantizer_state_dict is not None:
                    acts_artifact.store(quantizer_state_dict)
                load_from = cache.path.acts
            acts_artifact.publish(quantizer_state_dict, load_from)
            del quantizer_state_dict
        else:
            logger.info("- No need to generate/load activation quantizer settings")
            quantize_diffusion_activations(model, config, orig_state_dict=orig_state_dict)
        tools.logging.Formatter.indent_dec()
        del orig_state_dict
        gc.collect()
        torch.cuda.empty_cache()
    return model


def main(config: DiffusionPtqRunConfig, logging_level: int = tools.logging.DEBUG) -> DiffusionPipeline:
    """Post-training quantization of a diffusion model.

    Args:
        config (`DiffusionPtqRunConfig`):
            The diffusion model post-training quantization configuration.
        logging_level (`int`, *optional*, defaults to `logging.DEBUG`):
            The logging level.

    Returns:
        `DiffusionPipeline`:
            The diffusion pipeline with quantized model.
    """
    dist = DistributedPtqContext.create()
    config_path, log_path = dist.prepare_output(config.output)
    config.dump(path=config_path)
    tools.logging.setup(path=log_path, level=logging_level)
    logger = tools.logging.getLogger(__name__)

    logger.info("=== Configurations ===")
    tools.logging.info(config.formatted_str(), logger=logger)
    logger.info("=== Dumped Configurations ===")
    tools.logging.info(pprint.pformat(config.dump(), indent=2, width=120), logger=logger)
    logger.info("=== Output Directory ===")
    logger.info(config.output.job_dirpath)

    logger.info("=== Start Evaluating ===")
    logger.info("* Building diffusion model pipeline")
    tools.logging.Formatter.indent_inc()
    prepared = prepare_denoiser(config, dist=dist)
    pipeline = prepared.pipeline
    target_device, deferred_pipeline_move = prepared.target_device, prepared.deferred_pipeline_move
    released = release_unused_pipeline_components(pipeline, config)
    if released:
        logger.info(f"* Released {', '.join(released)}: this run neither generates nor evaluates")
    save_dirpath = os.path.join(config.output.running_job_dirpath, "cache")
    if config.save_model:
        if config.save_model.lower() in ("false", "none", "null", "nil"):
            save_model = False
        elif config.save_model.lower() in ("true", "default"):
            save_dirpath, save_model = os.path.join(config.output.running_job_dirpath, "model"), True
        else:
            save_dirpath, save_model = config.save_model, True
    else:
        save_model = False
    if "nf4" not in config.pipeline.name and "gguf" not in config.pipeline.name:
        model = prepared.model
        tools.logging.Formatter.indent_dec()
        model = ptq(
            model,
            config.quant,
            cache=config.cache,
            load_dirpath=config.load_from,
            save_dirpath=save_dirpath if dist.save_outputs else "",
            copy_on_save=config.copy_on_save,
            save_model=save_model and dist.save_outputs,
            cache_read_only=dist.cache_read_only,
            resume_dirpath=config.resume,
            dist=dist,
        )
    if config.pipeline.lora is not None:
        if isinstance(pipeline, torch.nn.Module):
            raise TypeError("LoRA loading requires a diffusion pipeline, not a bare denoising module")
        load_from = ""
        if config.quant.enabled_smooth:
            if config.load_from and dist.path_exists(os.path.join(config.load_from, "smooth.pt")):
                load_from = os.path.join(config.load_from, "smooth.pt")
            elif config.cache and config.cache.path and dist.path_exists(config.cache.path.smooth):
                load_from = config.cache.path.smooth
            elif dist.path_exists(os.path.join(save_dirpath, "smooth.pt")):
                load_from = os.path.join(save_dirpath, "smooth.pt")
            logger.info(f"* Loading smooth scales from {load_from}")
        config.pipeline.load_lora(pipeline, smooth_cache=torch.load(load_from) if load_from else None)
    if dist.save_outputs and config.text is not None and config.text.is_enabled():
        quantize_text_encoders(
            pipeline,
            config,
            save_dirpath=save_dirpath,
            save_model=save_model,
            deferred_pipeline_move=deferred_pipeline_move,
            target_device=target_device,
        )
    config.eval.gen_root = config.eval.gen_root.format(
        output=config.output.running_dirpath, job=config.output.running_job_dirname
    )
    if config.skip_eval and dist.save_outputs:
        logger.info("* Skipping generation and evaluation")
    elif dist.save_outputs:
        if isinstance(pipeline, torch.nn.Module):
            raise TypeError("Evaluation of a bare denoising module requires a plugin override")
        if deferred_pipeline_move and not config.skip_gen:
            offload_eval = bool(getattr(getattr(config.quant, "calib", None), "offload_layers", False))
            if offload_eval and hasattr(pipeline, "enable_sequential_cpu_offload"):
                # The pipeline was built on the host because the denoiser does not fit the
                # device; moving it wholesale for generation would undo exactly that. Stream
                # modules through the device instead, so generation runs on the same memory
                # budget the calibration did.
                logger.info(f"* Enabling sequential CPU offload for generation on {target_device}")
                pipeline.enable_sequential_cpu_offload(device=target_device)
                # Accelerate only manages registered submodules. The low-rank branches live in
                # forward hooks, so they would stay on the host while their inputs arrive on the
                # device; they are rank-64 factors, so pinning them to the device costs nothing.
                pinned = 0
                for component in pipeline.components.values():
                    if isinstance(component, torch.nn.Module):
                        for owned in iter_hook_owned_modules(component):
                            owned.to(device=target_device)
                            pinned += 1
                if pinned:
                    logger.info(f"* Pinned {pinned} hook-owned modules to {target_device}")
            else:
                pipeline = pipeline.to(target_device)
        logger.info(f"* Evaluating model {'(skipping generation)' if config.skip_gen else ''}")
        tools.logging.Formatter.indent_inc()
        results = config.eval.evaluate(pipeline, skip_gen=config.skip_gen, task=config.pipeline.task)
        tools.logging.Formatter.indent_dec()
        if results is not None:
            logger.info(f"* Saving results to {config.output.job_dirpath}")
            with open(config.output.get_running_job_path("results.json"), "w") as f:
                json.dump(results, f, indent=2, sort_keys=True)
    dist.finish_output(config.output)
    return pipeline


if __name__ == "__main__":
    parser = DiffusionPtqRunConfig.get_parser()
    config, _, unused_cfgs, unused_args, unknown_args = parser.parse_known_args(expand_selector_args(sys.argv[1:]))
    assert isinstance(config, DiffusionPtqRunConfig)
    if len(unused_cfgs) > 0:
        tools.logging.warning(f"Unused configurations: {unused_cfgs}")
    if unused_args is not None:
        tools.logging.warning(f"Unused arguments: {unused_args}")
    assert len(unknown_args) == 0, f"Unknown arguments: {unknown_args}"
    try:
        main(config, logging_level=tools.logging.DEBUG)
    except Exception as e:
        tools.logging.Formatter.indent_reset()
        tools.logging.error("=== Error ===")
        tools.logging.error(traceback.format_exc())
        tools.logging.shutdown()
        traceback.print_exc()
        # All torchrun workers share the same output lock.  Only rank 0 owns it;
        # allowing every rank to rename the directory races and can mask the
        # original failure with FileNotFoundError.
        if int(os.environ.get("RANK", "0")) == 0:
            config.output.unlock(error=True)
        raise e
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
