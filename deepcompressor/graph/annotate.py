# -*- coding: utf-8 -*-
"""Per-module annotations for an exported graph: what a transform did, and what shares a scale.

The topology alone cannot say why a module is quantized the way it is. Two facts are missing from
it, and neither is recoverable from a trace.

*What a transform did.* In the after graph ``attn.to_qkv`` is an ordinary Linear and the three
projections it was fused from are simply gone, so nothing on the page says that one weight scale now
covers all three. In the before graph the three are still separate and nothing says they are about
to be merged. The spec records the transform, so each side is told the other half: a source learns
what it was folded into, a target learns what it absorbed.

*What shares a quantization parameter.* Two kinds of sharing matter and the graph shows neither.
The members of a projection group share a weight transform — one low-rank branch fitted across all
of them. The modules reading one input tensor share the input quantizer and the smoothing scale,
which cuts across projection groups: a split-output Linear feeds q, k, v and the feed-forward
up-projection from a single tensor, so one smoothing scale has to serve all four.
``iter_projection_groups`` answers the first question and ``unite_shared_inputs`` the second.
"""

import typing as tp

from .spec import GraphTransform, GraphTransformSpec

__all__ = ["merge_annotations", "quantization_facts", "transform_effect", "transform_provenance"]

Annotations = dict[str, dict[str, tp.Any]]

# What each kind does to a scale, in the words the picture cannot say for itself.
_CONSEQUENCES: dict[str, str] = {
    "fuse_qkv": "{count} projections are quantized as one weight, on one input scale",
    "fuse_swiglu": "{count} projections are quantized as one weight, on one input scale",
    "split_output": "{count} projections read one input tensor, so one smoothing scale serves them all",
    "split_input": "each of the {count} input segments gets a scale of its own",
    "shift_unsigned": "the input is shifted so that it quantizes as unsigned",
}


def _introduced_paths(transform: GraphTransform) -> tuple[str, ...]:
    """The module paths a replacement adds underneath its own target path."""
    if transform.kind in ("split_input", "split_output"):
        # `from_linear` appends the remainder and drops empty segments, so the surviving widths are
        # exactly the sub-Linears it builds.
        widths = [int(width) for width in transform.parameters.get("widths", ()) if int(width) > 0]
        return tuple(f"{transform.target}.linears.{index}" for index in range(len(widths)))
    if transform.kind == "shift_unsigned":
        return (f"{transform.target}.linear",)
    return ()


def fusion_destination(transform: GraphTransform) -> str:
    """The path the fused weight actually ends up at.

    ``fuse_qkv`` puts it at the transform's own target, a name that did not exist before. Not so for
    ``fuse_swiglu``: its target is the feed-forward module, which is replaced by a
    ``FusedSwiGLUFeedForward`` holding the concatenated projection at its ``linear_1``. For a
    Lumina-style block that path is also one of the sources, so the absorber and one of the absorbed
    share a name, and only one of the two notes belongs on it.
    """
    if transform.kind == "fuse_swiglu":
        return f"{transform.target}.linear_1"
    return transform.target


def transform_effect(transform: GraphTransform) -> str:
    """What this transform does to a scale, in one sentence."""
    fusion = transform.kind.startswith("fuse")
    count = len(transform.sources) if fusion else len(_introduced_paths(transform))
    return _CONSEQUENCES.get(transform.kind, "").format(count=count)


def transform_provenance(spec: GraphTransformSpec) -> Annotations:
    """Map every module path a spec touches to what the transform did to it.

    One mapping covers both graphs. A path that only exists before the transform is annotated as a
    source, a path that only exists after it as a target, and a path that survives the transform
    under its own name — everything but a fusion — carries the same note on both sides.
    """
    annotations: Annotations = {}

    def note(path: str, **fields: tp.Any) -> None:
        annotations.setdefault(path, {}).update(fields)

    for transform in spec.transforms:
        introduced = _introduced_paths(transform)
        fusion = transform.kind.startswith("fuse")
        effect = transform_effect(transform)
        note(transform.target, transform=transform.kind, transform_effect=effect)
        if fusion:
            destination = fusion_destination(transform)
            note(destination, transform=transform.kind, transform_effect=effect, fused_from=list(transform.sources))
            if destination != transform.target:
                note(transform.target, replaced_by=[destination])
            for source in transform.sources:
                # The absorber keeps `fused_from` and must not also claim to have been absorbed.
                if source == destination:
                    continue
                note(source, transform=transform.kind, transform_effect=effect, fused_into=destination)
        elif introduced:
            note(transform.target, replaced_by=list(introduced))
            for path in introduced:
                note(path, transform=transform.kind, transform_effect=effect, carved_from=transform.target)
    for skipped in spec.skipped:
        for source in skipped.sources:
            note(source, transform_skipped=skipped.kind, transform_skip_reason=skipped.reason)
    return annotations


def quantization_facts(struct: tp.Any, *, quant_config: tp.Any = None) -> Annotations:
    """Map every key module to its quant key, its tier, and what it shares a scale with.

    ``quant_config`` is a ``DiffusionQuantConfig``; without one the built-in role table decides the
    tiers, which is what a model with no run configuration attached gets.
    """
    from deepcompressor.app.diffusion.nn.grouping import iter_projection_groups, unite_shared_inputs
    from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct
    from deepcompressor.app.diffusion.quant.layers import expand_layer_overrides

    # Mirrors `DiffusionQuantConfig.organize`, which is where the tiers a run actually applies are
    # resolved; reading them from anywhere else would let the picture disagree with the run.
    body_tier, overrides = "w4a4", []
    if quant_config is not None:
        body_tier = "w4a16" if getattr(quant_config, "recipe", None) == "w4a16-gptq" else "w4a4"
        overrides = list(getattr(quant_config, "layers", ()) or ())
    decisions = expand_layer_overrides(DiffusionModelStruct._get_default_key_map(), overrides, body_tier=body_tier)

    annotations: Annotations = {}
    for key, name, module, _parent, _field in struct.named_key_modules():
        facts: dict[str, tp.Any] = {"quant_key": key}
        decision = decisions.get(key)
        if decision is not None:
            facts["tier"] = decision.tier
            facts["techniques"] = [
                label
                for label, enabled in (
                    ("weights", decision.wgts),
                    ("inputs", decision.ipts),
                    ("outputs", decision.opts),
                    ("smooth", decision.smooth),
                    ("low-rank", decision.svd),
                    ("gptq", decision.gptq),
                )
                if enabled
            ]
        weight = getattr(module, "weight", None)
        if weight is not None:
            facts["weight_shape"] = list(weight.shape)
            facts["weight_dtype"] = str(weight.dtype)
        annotations[name] = facts

    # Grouping runs on the whole model rather than per block, so that the projections outside the
    # blocks are described too; the partition within a block is the same either way.
    groups = iter_projection_groups(struct)
    for group in groups:
        for name in group.module_names:
            annotations.setdefault(name, {}).update(
                weight_group=group.name, weight_group_members=list(group.module_names)
            )
    for group in unite_shared_inputs(groups):
        for name in group.module_names:
            annotations.setdefault(name, {}).update(
                input_group=group.input_cache_name, input_group_members=list(group.module_names)
            )
    return annotations


def merge_annotations(*sources: Annotations) -> Annotations:
    """Combine annotation mappings, with later sources winning on a shared field."""
    merged: Annotations = {}
    for source in sources:
        for path, fields in source.items():
            merged.setdefault(path, {}).update(fields)
    return merged
