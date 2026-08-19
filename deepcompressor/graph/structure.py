# -*- coding: utf-8 -*-
"""Derive model structure from declarations and runtime graph evidence."""

import argparse
import dataclasses
import fnmatch
import json
import os
import typing as tp
from collections import defaultdict

import torch.nn as nn

from .probe import probe_module
from .spec import GraphModuleCall, GraphTrace, GraphTransformSpec

__all__ = [
    "StructureEvidence",
    "StructureValidationReport",
    "compare_structure_to_struct",
    "derive_structure_evidence",
]


@dataclasses.dataclass(frozen=True)
class StructureEvidence:
    model_type: str
    declared_block_types: tuple[str, ...]
    block_paths: tuple[str, ...]
    module_order: tuple[str, ...]
    prev_module_paths: tuple[str, ...]
    post_module_paths: tuple[str, ...]
    shared_input_groups: tuple[tuple[str, ...], ...]
    roles: dict[str, str]
    casting_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, tp.Any]:
        return dataclasses.asdict(self)

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


@dataclasses.dataclass(frozen=True)
class StructureValidationReport:
    block_paths_match: bool
    missing_block_paths: tuple[str, ...]
    extra_block_paths: tuple[str, ...]
    prev_paths_match: bool
    missing_prev_paths: tuple[str, ...]
    extra_prev_paths: tuple[str, ...]
    post_paths_match: bool
    missing_post_paths: tuple[str, ...]
    extra_post_paths: tuple[str, ...]
    inferred_prev_roles: tuple[str, ...]
    declared_prev_roles: tuple[str, ...]
    inferred_post_roles: tuple[str, ...]
    declared_post_roles: tuple[str, ...]

    @property
    def matches(self) -> bool:
        return (
            self.block_paths_match
            and self.prev_paths_match
            and self.post_paths_match
            and set(self.inferred_prev_roles) == set(self.declared_prev_roles)
            and set(self.inferred_post_roles) == set(self.declared_post_roles)
        )


def _declared_block_types(model: nn.Module) -> tuple[str, ...]:
    repeated = getattr(model, "_repeated_blocks", None) or ()
    no_split = getattr(model, "_no_split_modules", None) or ()
    if isinstance(repeated, str):
        repeated = (repeated,)
    if isinstance(no_split, str):
        no_split = (no_split,)
    # `_no_split_modules` also contains embeddings and other atomic helpers on some models.
    block_no_split = (name for name in no_split if "Block" in name)
    return tuple(dict.fromkeys((*repeated, *block_no_split)))


def _is_leaf_call(call: GraphModuleCall) -> bool:
    return call.module_type.endswith((".Linear", ".Conv2d", ".Embedding"))


def _infer_role(path: str) -> str:
    lowered = path.lower()
    name = path.rsplit(".", 1)[-1].lower()
    if any(
        token in lowered
        for token in ("time_embed", "time_caption_embed", "time_guidance_embed", "time_text_embed")
    ):
        return "time_embed"
    if any(token in lowered for token in ("double_stream_modulation", "single_stream_modulation")):
        return "time_embed"
    if name in ("context_embedder", "caption_projection", "txt_in"):
        return "text_embed"
    if any(token in name for token in ("x_embedder", "patch_embed", "patch_embedding", "img_in", "conv_in")):
        return "input_embed"
    if path == "norm_out" or path.startswith("norm_out.") or name == "proj_out":
        return "output_embed"
    if any(token in name for token in ("to_q", "q_proj", "to_k", "k_proj", "to_v", "v_proj", "qkv")):
        return "attn_qkv_proj"
    if any(token in name for token in ("to_out", "out_proj", "o_proj")):
        return "attn_out_proj"
    if any(token in name for token in ("up_proj", "linear_1", "linear_3", "w1", "w3")):
        return "ffn_up_proj"
    if any(token in name for token in ("down_proj", "linear_2", "w2")):
        return "ffn_down_proj"
    if "norm" in name:
        return "transformer_norm"
    if any(token in name for token in ("mod", "adaln")):
        return "transformer_mod"
    if "embed" in name:
        return "embed"
    if name in ("proj_in", "context_embedder"):
        return "transformer_proj_in"
    if name in ("proj_out",):
        return "transformer_proj_out"
    return ""


def _casting_warnings(model: nn.Module, roles: dict[str, str]) -> tuple[str, ...]:
    patterns = tuple(getattr(model, "_skip_layerwise_casting_patterns", ()) or ())
    patterns += tuple(getattr(model, "_keep_in_fp32_modules", ()) or ())
    warnings = []
    for path, role in roles.items():
        if any(fnmatch.fnmatchcase(path, f"*{pattern}*") for pattern in patterns) and role not in (
            "embed",
            "transformer_norm",
            "transformer_mod",
        ):
            warnings.append(f"casting-sensitive path has non-bf16 role prior: {path} -> {role or 'unknown'}")
    return tuple(warnings)


def derive_structure_evidence(model: nn.Module, trace: GraphTrace) -> StructureEvidence:
    """Apply the declaration -> execution -> tensor-sharing evidence cascade."""
    declared_types = _declared_block_types(model)
    named_modules = dict(model.named_modules())

    def is_declared_block(call: GraphModuleCall) -> bool:
        module = named_modules.get(call.path)
        return module is not None and any(
            cls.__name__ in declared_types for cls in type(module).__mro__
        )

    block_paths = tuple(
        dict.fromkeys(call.path for call in trace.modules if is_declared_block(call))
    )
    leaf_calls = [call for call in trace.modules if _is_leaf_call(call)]
    module_order = tuple(call.path for call in leaf_calls)
    block_indexes = [
        index
        for index, call in enumerate(leaf_calls)
        if any(call.path == path or call.path.startswith(f"{path}.") for path in block_paths)
    ]
    if block_indexes:
        last_block = max(block_indexes)

        def belongs_to_block(call: GraphModuleCall) -> bool:
            return any(call.path == path or call.path.startswith(f"{path}.") for path in block_paths)

        prev_paths = tuple(
            call.path
            for index, call in enumerate(leaf_calls)
            if index <= last_block and not belongs_to_block(call)
        )
        post_paths = tuple(
            call.path
            for index, call in enumerate(leaf_calls)
            if index > last_block and not belongs_to_block(call)
        )
    else:
        prev_paths, post_paths = (), ()
    shared = defaultdict(list)
    for call in leaf_calls:
        if call.inputs:
            shared[call.inputs[0]].append(call.path)
    shared_groups = tuple(
        tuple(dict.fromkeys(paths)) for paths in shared.values() if len(set(paths)) > 1
    )
    roles = {path: role for path in module_order if (role := _infer_role(path))}
    return StructureEvidence(
        model_type=trace.model_type,
        declared_block_types=declared_types,
        block_paths=block_paths,
        module_order=module_order,
        prev_module_paths=prev_paths,
        post_module_paths=post_paths,
        shared_input_groups=shared_groups,
        roles=roles,
        casting_warnings=_casting_warnings(model, roles),
    )


def compare_structure_to_struct(
    model: nn.Module,
    evidence: StructureEvidence,
    struct: tp.Any,
    graph_spec: GraphTransformSpec | None = None,
) -> StructureValidationReport:
    def canonical_paths(path: str) -> tuple[str, ...]:
        if graph_spec is None:
            return (path,)
        for transform in graph_spec.transforms:
            if transform.kind == "shift_unsigned" and path == f"{transform.target}.linear":
                return (transform.target,)
            if transform.kind in ("split_input", "split_output") and path.startswith(
                f"{transform.target}.linears."
            ):
                return (transform.target,)
            if transform.kind == "fuse_qkv" and path == transform.target:
                return transform.sources
            if transform.kind == "fuse_swiglu":
                if path == f"{transform.target}.linear_1":
                    return transform.sources
                if path == f"{transform.target}.linear_2":
                    source_parent = transform.sources[0].rpartition(".")[0]
                    source_names = {source.rpartition(".")[-1] for source in transform.sources}
                    down_name = (
                        "linear_2"
                        if {"linear_1", "linear_3"}.issubset(source_names)
                        else "down_proj" if {"gate_proj", "up_proj"}.issubset(source_names) else "w2"
                    )
                    return (f"{source_parent}.{down_name}" if source_parent else down_name,)
        return (path,)

    module_paths = {id(module): path for path, module in model.named_modules()}
    declared_blocks = tuple(
        module_paths.get(id(block.module), "<unregistered>") for block in struct.block_structs
    )
    declared_prev = {
        canonical_name: key
        for module_struct in struct.pre_module_structs.values()
        for key, name, *_ in module_struct.named_key_modules()
        for canonical_name in canonical_paths(name)
    }
    declared_post = {
        canonical_name: key
        for module_struct in struct.post_module_structs.values()
        for key, name, *_ in module_struct.named_key_modules()
        for canonical_name in canonical_paths(name)
    }
    inferred_prev_paths = set(evidence.prev_module_paths)
    inferred_post_paths = set(evidence.post_module_paths)
    declared_prev_paths = set(declared_prev)
    declared_post_paths = set(declared_post)
    inferred_prev = tuple(
        dict.fromkeys(evidence.roles[path] for path in evidence.prev_module_paths if path in evidence.roles)
    )
    inferred_post = tuple(
        dict.fromkeys(evidence.roles[path] for path in evidence.post_module_paths if path in evidence.roles)
    )
    return StructureValidationReport(
        block_paths_match=declared_blocks == evidence.block_paths,
        missing_block_paths=tuple(path for path in declared_blocks if path not in evidence.block_paths),
        extra_block_paths=tuple(path for path in evidence.block_paths if path not in declared_blocks),
        prev_paths_match=inferred_prev_paths == declared_prev_paths,
        missing_prev_paths=tuple(sorted(declared_prev_paths - inferred_prev_paths)),
        extra_prev_paths=tuple(sorted(inferred_prev_paths - declared_prev_paths)),
        post_paths_match=inferred_post_paths == declared_post_paths,
        missing_post_paths=tuple(sorted(declared_post_paths - inferred_post_paths)),
        extra_post_paths=tuple(sorted(inferred_post_paths - declared_post_paths)),
        inferred_prev_roles=inferred_prev,
        declared_prev_roles=tuple(dict.fromkeys(declared_prev.values())),
        inferred_post_roles=inferred_post,
        declared_post_roles=tuple(dict.fromkeys(declared_post.values())),
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare derived structure evidence with the current struct")
    parser.add_argument("configs", nargs="+", help="Diffusion model and quantization YAML files")
    parser.add_argument("--sample", help="Calibration .pt sample; defaults to the first configured sample")
    parser.add_argument("--output", required=True, help="Output JSON report")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import torch

    from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
    from deepcompressor.app.diffusion.models import model_plugin_registry
    from deepcompressor.utils.common import tree_map
    from deepcompressor.graph.transform import prune_graph_transform_sources
    from deepcompressor.graph.workflow import prepare_graph_transforms

    config, _ = DiffusionPtqRunConfig.get_parser().parse_args(args.configs)
    if args.sample:
        if not os.path.isfile(args.sample):
            raise FileNotFoundError(f"Calibration sample not found: {args.sample}")
        sample = torch.load(args.sample, map_location=args.device, weights_only=False)
    else:
        sample = config.quant.calib.load_sample(map_location=args.device)
    plugin = model_plugin_registry.maybe_get(config.pipeline.name)
    automatic_graph_spec = (
        plugin.automatic_graph_spec_path(config.pipeline) if plugin is not None else ""
    )
    use_graph_transform = bool(
        config.graph_spec
        or config.refresh_graph_spec
        or automatic_graph_spec
    )
    pipeline = config.pipeline.build(device=args.device, apply_patches=not use_graph_transform)
    model = plugin.extract_model(pipeline) if plugin is not None else (
        pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer
    )

    def move(value):
        return value.to(args.device) if isinstance(value, torch.Tensor) else value

    input_args = tree_map(move, sample.get("input_args", ()))
    input_kwargs = tree_map(move, sample.get("input_kwargs", {}))
    trace = probe_module(model, *input_args, probe_config={"pipeline": config.pipeline.name}, **input_kwargs)
    graph_spec = None
    if use_graph_transform:
        spec_path = config.graph_spec or automatic_graph_spec or os.path.join(
            "configs", "graph", f"{config.pipeline.name}.graph.yaml"
        )
        graph_spec = prepare_graph_transforms(
            model,
            *input_args,
            spec_path=spec_path,
            refresh=config.refresh_graph_spec,
            trace=trace,
            probe_config={"pipeline": config.pipeline.name},
            **input_kwargs,
        )
    evidence = derive_structure_evidence(model, trace)
    payload = {"evidence": evidence.to_dict()}
    try:
        from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct

        struct = DiffusionModelStruct.construct(model if isinstance(pipeline, nn.Module) else pipeline)
        report = compare_structure_to_struct(model, evidence, struct, graph_spec=graph_spec)
        if graph_spec is not None:
            prune_graph_transform_sources(
                model,
                graph_spec,
                verification_args=tuple(input_args),
                verification_kwargs=input_kwargs,
            )
        payload["validation"] = dataclasses.asdict(report)
        payload["validation"]["matches"] = report.matches
    except Exception as error:
        payload["validation_error"] = f"{type(error).__name__}: {error}"
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
