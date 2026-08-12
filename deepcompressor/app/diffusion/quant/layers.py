# -*- coding: utf-8 -*-
"""Ordered modelopt-style layer selection rules."""

import fnmatch
import re
import typing as tp
from dataclasses import dataclass

from omniconfig import configclass

from deepcompressor.utils import tools

__all__ = [
    "BUILTIN_LAYER_OVERRIDES",
    "LayerQuantDecision",
    "LayerQuantOverride",
    "expand_layer_overrides",
]


@dataclass(frozen=True)
class LayerQuantDecision:
    wgts: bool
    ipts: bool
    opts: bool
    smooth: bool
    svd: bool
    gptq: bool
    tier: str


_TIER_DECISIONS = {
    "w4a4": LayerQuantDecision(True, True, True, True, True, True, "w4a4"),
    "w4a16": LayerQuantDecision(True, False, False, False, False, True, "w4a16"),
    "bf16": LayerQuantDecision(False, False, False, False, False, False, "bf16"),
}


@configclass
@dataclass(frozen=True)
class LayerQuantOverride:
    """One ordered match rule; explicit fields override the selected tier."""

    match: str
    tier: str = "w4a4"
    wgts: bool | None = None
    ipts: bool | None = None
    opts: bool | None = None
    smooth: bool | None = None
    svd: bool | None = None
    gptq: bool | None = None

    def decision(self) -> LayerQuantDecision:
        tier = self.tier.lower()
        if tier not in _TIER_DECISIONS:
            raise ValueError(f"Unknown layer quantization tier: {self.tier}")
        default = _TIER_DECISIONS[tier]
        return LayerQuantDecision(
            wgts=default.wgts if self.wgts is None else self.wgts,
            ipts=default.ipts if self.ipts is None else self.ipts,
            opts=default.opts if self.opts is None else self.opts,
            smooth=default.smooth if self.smooth is None else self.smooth,
            svd=default.svd if self.svd is None else self.svd,
            gptq=default.gptq if self.gptq is None else self.gptq,
            tier=tier,
        )


def _builtin_layer_overrides(body_tier: str = "w4a4") -> tuple[LayerQuantOverride, ...]:
    return (
        LayerQuantOverride(match="role:embed", tier="bf16"),
        LayerQuantOverride(match="role:resblock_conv", tier="w4a4", smooth=False, svd=False),
        LayerQuantOverride(match="role:resblock_shortcut", tier="bf16"),
        LayerQuantOverride(match="role:resblock_time_proj", tier="bf16"),
        LayerQuantOverride(match="role:transformer_proj_in", tier="bf16"),
        LayerQuantOverride(match="role:transformer_proj_out", tier="bf16"),
        LayerQuantOverride(match="role:down_sample", tier="bf16"),
        LayerQuantOverride(match="role:up_sample", tier="bf16"),
        LayerQuantOverride(match="role:attn", tier=body_tier),
        LayerQuantOverride(match="role:attn_add", tier=body_tier),
        LayerQuantOverride(match="role:ffn", tier=body_tier),
        LayerQuantOverride(match="role:ffn_add", tier=body_tier),
        LayerQuantOverride(match="role:transformer_norm", tier="w4a16"),
        LayerQuantOverride(match="role:transformer_add_norm", tier="w4a16"),
        # `transformer_mod` is deliberately absent. Only a model that keeps its modulation outside
        # the norms has modules under that role, and both that do say what they want in their own
        # configuration. A default here would name the role in every model's skip lists, including
        # the models that have nothing under it, and the skip lists are what caches are named after.
        # A plugin that wires up `mod` has to add its own rule.
    )


BUILTIN_LAYER_OVERRIDES = _builtin_layer_overrides()


def _match_keys(
    expression: str,
    key_map: dict[str, set[str]],
    class_names: dict[str, set[str]],
    *,
    strict_role: bool = True,
) -> set[str]:
    concrete_keys = set().union(*key_map.values()) if key_map else set()
    if expression.startswith("role:"):
        role = expression.removeprefix("role:")
        if role not in key_map:
            if strict_role:
                raise KeyError(f"Unknown layer role: {role}")
            return set()
        return set(key_map[role])
    if expression.startswith("class:"):
        class_pattern = expression.removeprefix("class:")
        return {
            key
            for key, names in class_names.items()
            if any(fnmatch.fnmatchcase(name, class_pattern) for name in names)
        }
    if expression.startswith("re:"):
        pattern = re.compile(expression.removeprefix("re:"))
        matched = {key for key in concrete_keys if pattern.search(key)}
        for role, keys in key_map.items():
            if pattern.search(role):
                matched.update(keys)
        return matched
    matched = {key for key in concrete_keys if fnmatch.fnmatchcase(key, expression)}
    for role, keys in key_map.items():
        if fnmatch.fnmatchcase(role, expression):
            matched.update(keys)
    return matched


def expand_layer_overrides(
    key_map: dict[str, set[str]],
    overrides: tp.Iterable[LayerQuantOverride],
    *,
    include_defaults: bool = True,
    class_names: dict[str, set[str]] | None = None,
    body_tier: str = "w4a4",
) -> dict[str, LayerQuantDecision]:
    """Resolve ordered rules to concrete keys, with later rules winning."""
    defaults = _builtin_layer_overrides(body_tier) if include_defaults else ()
    rules = (*defaults, *overrides)
    decisions = {}
    for index, rule in enumerate(rules):
        decision = rule.decision()
        for key in _match_keys(
            rule.match,
            key_map,
            class_names or {},
            strict_role=index >= len(defaults),
        ):
            decisions[key] = decision
    # A key no rule reaches gets no decision, which puts it in no skip list -- and a key in no
    # skip list is quantized on every axis. That is the least safe of the possible defaults for
    # the person most likely to hit it: a plugin author who read the table, saw their role was
    # not in it, and concluded nothing would touch it. Naming them is the least this can do.
    # Over the concrete keys, which is what a decision is indexed by --  is keyed by
    # role, and comparing those two namespaces reports every role as unmatched.
    concrete = set().union(*key_map.values()) if key_map else set()
    unmatched = sorted(key for key in concrete if key not in decisions)
    if unmatched:
        logger = tools.logging.getLogger(f"{__name__}.Layers")
        logger.warning(
            "- %d key(s) match no layer rule and will be quantized on every axis by default: %s. "
            "Add a rule naming each of them, with the tier it should have.",
            len(unmatched),
            ", ".join(unmatched),
        )
    return decisions
