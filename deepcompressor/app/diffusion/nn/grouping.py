# -*- coding: utf-8 -*-
"""Input-sharing groups for diffusion calibration passes.

Every calibration pass needs the same fact: which key modules read the same input tensor.
Smoothing needs one scale per group, activation quantization one quantizer, the low-rank
branch one shared ``a`` matrix, and GPTQ needs to know whose cached input to read. Deriving
that fact separately in each pass is how the passes drifted apart, so it is derived once here,
by partitioning the module enumeration the passes already agree on.

The rules stay on the structs: a struct answers which of its inputs a field reads
(``input_group_id``), what to replay to measure that field's error (``eval_target``), and, for
a block, whether two of its children read one tensor (``merge_input_group``). A new model
teaches every pass about its topology by answering those three questions.

Grouping has two granularities, because sharing an input and sharing a weight transform are
not the same thing. A parallel block feeds its attention and its feed-forward from one tensor,
so they share one cache entry and one input quantizer, yet the low-rank branch keeps their
weights apart: one shared ``a`` matrix across both would change the exported branch shapes.
``iter_projection_groups`` therefore groups within a child struct and tags each group with the
input it reads, and ``unite_shared_inputs`` collapses the groups that read the same input.
"""

import typing as tp
from dataclasses import dataclass, field, replace

import torch.nn as nn

from .struct import DiffusionBlockStruct, DiffusionModuleStruct, EvalPlan

__all__ = ["EvalTarget", "ProjectionGroup", "iter_projection_groups", "unite_shared_inputs"]


@dataclass(frozen=True)
class EvalTarget:
    """A struct's replay plan, with the cache it reads resolved against its group."""

    module: tp.Any
    """The module, or a callable that picks one output of it."""
    name: str
    cache_name: str
    """The module whose cached input feeds the replay."""
    kwargs: dict[str, tp.Any] | None
    scope: tp.Any = field(repr=False, default=None)
    """The struct whose key modules the replay runs, if it replays more than one module.

    A pass that compares against an unquantized reference has to restore the original weights
    of everything the replay touches, not only of the weight it is calibrating.
    """

    @staticmethod
    def resolve(plan: EvalPlan, *, group_input_cache_name: str, member_names: tp.Sequence[str]) -> "EvalTarget":
        """Resolve which cached input the plan replays from.

        Only the group knows where its shared input is cached, so a plan that replays a member,
        or that says it re-reads the shared input, is pointed at that cache here. Every other
        plan runs a module the group does not contain, which is cached under its own name.
        """
        reads_group_input = plan.reads_group_input or plan.name in member_names
        cache_name = group_input_cache_name if reads_group_input else plan.name
        return EvalTarget(plan.module, plan.name, cache_name, plan.kwargs, plan.scope)


@dataclass(frozen=True)
class ProjectionGroup:
    """A set of key modules that consume the same input tensor."""

    name: str
    """The anchor module name, which identifies the group in caches and state dicts."""
    modules: tuple[nn.Module, ...]
    module_names: tuple[str, ...]
    member_keys: tuple[str, ...]
    """The quantization key of each member, under which its own weight is quantized."""
    field_names: tuple[str, ...]
    member_evals: tuple[EvalTarget, ...] = field(repr=False)
    """What to replay for each member; a pass calibrating one weight at a time needs its own."""
    input_id: tp.Hashable = field(repr=False)
    """Identifies the input tensor the members read; equal ids mean one tensor."""
    input_cache_name: str
    """The module whose cached input covers every group that reads this tensor."""
    channels_dim: int
    anchor: int = 0
    """Which member names the group.

    The members keep the order the model enumerates them in, because that order fixes the row
    order of a shared low-rank branch and therefore of the exported checkpoint. Which member
    the group is named after is a separate, purely cosmetic choice that the struct makes.
    """
    spans: tuple[int, ...] = ()
    """How many members each group united into this one contributed.

    A transform fitted across the members - a shared low-rank branch - has to stop at these
    boundaries: the united groups read one tensor, but each keeps a transform of its own.
    """
    parent: tp.Any = field(repr=False, default=None)

    @property
    def eval(self) -> EvalTarget:
        """What to replay to measure the whole group's error."""
        return self.member_evals[self.anchor]

    @property
    def eval_module(self) -> tp.Any:
        return self.eval.module

    @property
    def eval_name(self) -> str:
        return self.eval.name

    @property
    def eval_cache_name(self) -> str:
        return self.eval.cache_name

    @property
    def eval_kwargs(self) -> dict[str, tp.Any] | None:
        return self.eval.kwargs

    @property
    def key(self) -> str:
        """The key that decides how the shared input is quantized.

        A united group can span an attention key and a feed-forward key. One input tensor
        cannot have two quantizers, so the anchor's key wins.
        """
        return self.member_keys[self.anchor]

    @property
    def keys(self) -> tuple[str, ...]:
        """The distinct member keys, anchor first."""
        return tuple(dict.fromkeys((self.key, *self.member_keys)))

    @property
    def module(self) -> nn.Module:
        return self.modules[self.anchor]

    @property
    def field_name(self) -> str:
        return self.field_names[self.anchor]

    def named_modules(self) -> tp.Iterator[tuple[str, str, nn.Module, EvalTarget]]:
        """Iterate the members as ``(key, name, module, eval_target)``."""
        return zip(self.member_keys, self.module_names, self.modules, self.member_evals, strict=True)

    def take(self, index: int) -> "ProjectionGroup":
        """Return a group holding a single member, still reading the shared input."""
        return replace(
            self,
            name=self.module_names[index],
            modules=(self.modules[index],),
            module_names=(self.module_names[index],),
            member_keys=(self.member_keys[index],),
            field_names=(self.field_names[index],),
            member_evals=(self.member_evals[index],),
            anchor=0,
            spans=(1,),
        )

    def __len__(self) -> int:
        return len(self.modules)


def _channels_dim(modules: tp.Sequence[nn.Module], name: str) -> int:
    if isinstance(modules[0], nn.Conv2d):
        if not all(isinstance(module, nn.Conv2d) for module in modules):
            raise RuntimeError(f"Group {name} mixes convolutions with other module types")
        return 1
    return -1


def _anchor_index(entries: list[tuple], parent: tp.Any) -> int:
    """Return the member the struct wants the group named after.

    The anchor names the group's cache entry and its state dict keys, so a struct that has
    always used a particular projection as its anchor keeps saying so and stays compatible
    with the caches it wrote before. It does not reorder the members: their order fixes the
    row order of a shared low-rank branch, which is written into the exported checkpoint.
    """
    choose = getattr(parent, "input_group_anchor", None)
    suffix = choose(entries[0][4]) if choose is not None else None
    if suffix is None:
        return 0
    return next((index for index, entry in enumerate(entries) if entry[4].endswith(suffix)), 0)


def iter_projection_groups(
    layer: DiffusionModuleStruct | DiffusionBlockStruct,
    *,
    layer_kwargs: dict[str, tp.Any] | None = None,
) -> list[ProjectionGroup]:
    """Partition a layer's key modules into groups that share one input tensor.

    The partition is built from ``named_key_modules``, so every key module lands in exactly
    one group and no pass can disagree with another about what the layer contains. A struct
    that yields a field its own grouping rule does not recognise fails loudly instead of
    silently becoming a group of its own.
    """
    layer_kwargs = layer_kwargs or {}
    order: list[tp.Hashable] = []
    members: dict[tp.Hashable, list[tuple[str, str, nn.Module, tp.Any, str]]] = {}
    input_ids: dict[tp.Hashable, tp.Hashable] = {}
    for entry in layer.named_key_modules():
        _, module_name, _, parent, field_name = entry
        # Pre/post module structs report the enclosing struct as the parent and own no grouping
        # rule; each of their modules reads an input of its own.
        resolver = getattr(parent, "input_group_id", None)
        sub_id = resolver(module_name, field_name) if resolver is not None else None
        if sub_id is None:
            group_id = input_id = ("module", module_name)
        else:
            group_id = input_id = (id(parent), sub_id)
            # The enclosing block gets the last word on the input: it is the only struct that
            # can see two of its children reading one tensor.
            merge = getattr(getattr(parent, "parent", None), "merge_input_group", None)
            if merge is not None:
                input_id = merge(group_id, parent, field_name)
        if group_id not in members:
            order.append(group_id)
            members[group_id] = []
            input_ids[group_id] = input_id
        elif input_ids[group_id] != input_id:
            raise RuntimeError(
                f"{module_name} was grouped with {members[group_id][0][1]} but was assigned a different input"
            )
        members[group_id].append(entry)

    anchors = {group_id: _anchor_index(entries, entries[0][3]) for group_id, entries in members.items()}

    # The first group reading a tensor owns its cache, so that every other group reading it
    # asks for the same cache entry.
    cache_owners: dict[tp.Hashable, str] = {}
    for group_id in order:
        cache_owners.setdefault(input_ids[group_id], members[group_id][anchors[group_id]][1])

    groups: list[ProjectionGroup] = []
    for group_id in order:
        entries = members[group_id]
        anchor = entries[anchors[group_id]]
        parent = anchor[3]
        modules = tuple(entry[2] for entry in entries)
        module_names = tuple(entry[1] for entry in entries)
        input_cache_name = cache_owners[input_ids[group_id]]
        resolve_eval = getattr(parent, "eval_target", None)
        member_evals = []
        for entry in entries:
            if resolve_eval is None:
                plan = EvalPlan(entry[2], entry[1])
            else:
                plan = resolve_eval(entry[2], entry[1], entry[4], layer_kwargs)
            member_evals.append(
                EvalTarget.resolve(plan, group_input_cache_name=input_cache_name, member_names=module_names)
            )
        groups.append(
            ProjectionGroup(
                name=anchor[1],
                modules=modules,
                module_names=module_names,
                member_keys=tuple(entry[0] for entry in entries),
                field_names=tuple(entry[4] for entry in entries),
                member_evals=tuple(member_evals),
                input_id=input_ids[group_id],
                input_cache_name=input_cache_name,
                channels_dim=_channels_dim(modules, anchor[1]),
                anchor=anchors[group_id],
                spans=(len(entries),),
                parent=parent,
            )
        )
    return groups


def unite_shared_inputs(groups: tp.Sequence[ProjectionGroup]) -> list[ProjectionGroup]:
    """Collapse the groups that read the same input tensor into one group each.

    Anything attached to the input itself - the cache entry, the input quantizer, the
    smoothing scale - must be decided once per tensor, which is what these groups describe.
    """
    united: dict[tp.Hashable, ProjectionGroup] = {}
    order: list[tp.Hashable] = []
    for group in groups:
        head = united.get(group.input_id)
        if head is None:
            order.append(group.input_id)
            united[group.input_id] = group
            continue
        modules = head.modules + group.modules
        united[group.input_id] = replace(
            head,
            modules=modules,
            module_names=head.module_names + group.module_names,
            member_keys=head.member_keys + group.member_keys,
            field_names=head.field_names + group.field_names,
            member_evals=head.member_evals + group.member_evals,
            channels_dim=_channels_dim(modules, head.name),
            spans=head.spans + group.spans,
        )
    return [united[input_id] for input_id in order]
