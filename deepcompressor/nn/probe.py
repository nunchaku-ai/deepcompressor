# -*- coding: utf-8 -*-
"""What the fake quantization actually did to a model.

A generation-and-score evaluation answers one question -- is the quantized model still good --
and answers it slowly, at the end, with a number that does not say which module to look at. Most
of the time what has gone wrong is structural and local: a module the configuration never keyed,
so it runs in full precision and the checkpoint is a lie; a module keyed twice; a low-rank branch
that was meant to absorb the outliers and did not. None of that shows up in a score, and all of
it shows up here.

The probe walks the model once, with real inputs, and for every module the quantization was
supposed to touch it reports two things.

The first is what is attached. Fake quantization is simulated by hooks -- an input quantizer is a
pre-forward hook, an output quantizer a post-forward hook, a low-rank branch a hook that is both
-- so counting and naming the hooks on a module is a direct reading of what will happen to it at
inference. A module the configuration meant to quantize and left bare has no hooks, and the count
says so before any tensor is compared.

The second is what it costs. Every module is run twice on the same input, once as it now stands
and once with its original weight restored and its hooks paused, and the two are compared. That
is a *local*, teacher-forced measurement: the input is held fixed, so the number is this module's
own contribution and not the drift it inherited from the modules before it. Drift accumulates and
makes every layer downstream of a bad one look bad; holding the input fixed is what makes the
report point at the culprit rather than at its victims.

Three comparisons come out of it, and each is reported as both a scalar and a distribution:

- the **weight**, quantized against original -- what the weight quantizer alone did;
- the **input**, as the module receives it against as it was handed over -- what the input
  quantizer alone did, which is zero when activations are not quantized;
- the **output**, against the output the original module would have produced from the same
  input -- the whole local effect, weight and input quantization and low-rank compensation
  together. This is the one that matters, and it is not the sum of the other two.

The distributions are what make the scalars readable. A relative error of 2% means something
different for a weight whose values are packed around zero than for one with a long tail, and the
paired histograms -- the values themselves beside the errors made on them -- show which. A module
whose error histogram is as wide as its value histogram has been destroyed; one whose error is
concentrated at the extremes is clipping, and wants a wider range rather than more bits.

Nothing is kept. The tensors involved are far too large to hold for a whole model, so the moments
and the bin counts are taken as each tensor passes and the tensor is dropped.
"""

import os
import re
import typing as tp
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from ..quantizer.processor import Quantizer
from ..calib.rotate import BlockHadamardHook
from ..utils.hooks.branch import AccumBranchHook
from ..utils.hooks.hook import Hook
from ..utils.hooks.processor import ProcessHook
from .patch.linear import ShiftedLinear

__all__ = [
    "Distribution",
    "Comparison",
    "HookInfo",
    "ModuleProbe",
    "FakeQuantProbe",
    "describe_hooks",
    "unwrap_weight_module",
]


def unwrap_weight_module(module: nn.Module) -> nn.Module:
    """Return the module that actually owns the weight, seeing through the shift wrapper."""
    return module.linear if isinstance(module, ShiftedLinear) else module


# region description of what is attached


@dataclass(frozen=True)
class HookInfo:
    """One hook attached to a module, named by what it does rather than by its class."""

    kind: str
    """What the hook does: ``input quantizer``, ``output quantizer``, ``low-rank branch``, ..."""
    stage: str
    """When it runs: ``pre``, ``post``, or ``pre+post``."""
    detail: str
    """Whatever identifies this one in particular -- the quantizer's key, the branch's rank."""
    active: bool
    """Whether it is currently doing anything. A deactivated hook is attached and inert."""
    quantizing: bool
    """Whether this hook is what makes the module's arithmetic fake-quantized."""


def _quantizer_detail(processor: tp.Any) -> str:
    """Name a quantizer by its key and the dtype it quantizes to, as far as it will say."""
    key = getattr(processor, "key", "") or ""
    config = getattr(processor, "config", None)
    steps = getattr(config, "steps", None) or ()
    dtypes = [str(getattr(step, "quant_dtype", "")) for step in steps]
    dtypes = [dtype for dtype in dtypes if dtype]
    if key and dtypes:
        return f"{key} -> {'/'.join(dtypes)}"
    return key or "/".join(dtypes)


def _readable(name: str) -> str:
    """``ActivationSmoother`` -> ``activation smoother``."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def _describe_hook(hook: tp.Any, stage: str) -> HookInfo:
    """Say what a single registered callback is."""
    if isinstance(hook, ProcessHook):
        is_output = hook.post and not hook.pre
        processor = hook.processor
        if not isinstance(processor, Quantizer):
            # A processor that is not a quantizer is part of the module's arithmetic rather than
            # an approximation of it -- a smoothing scale is the one that matters, and its
            # counterpart is already folded into the weight. Naming it a quantizer overstates
            # what quantization did, and silencing it for the reference forward would compare
            # the module against something it never was.
            return HookInfo(
                kind=_readable(type(processor).__name__),
                stage=stage,
                detail="",
                active=hook.activated and processor.is_enabled(),
                quantizing=False,
            )
        return HookInfo(
            kind="output quantizer" if is_output else "input quantizer",
            stage=stage,
            detail=_quantizer_detail(processor),
            active=hook.activated and processor.is_enabled(),
            quantizing=True,
        )
    if isinstance(hook, AccumBranchHook):
        rank = getattr(hook.branch, "rank", None)
        return HookInfo(
            kind="low-rank branch",
            stage=stage,
            detail="detached" if hook.branch is None else f"rank {rank}",
            active=hook.activated and hook.branch is not None,
            quantizing=True,
        )
    if isinstance(hook, BlockHadamardHook):
        # Part of the module's arithmetic, like the smoothing scale: the weight it feeds already
        # holds W M, so the reference forward keeps it running.
        return HookInfo(
            kind="input rotation",
            stage=stage,
            detail=f"block Hadamard G={hook.group_size}",
            active=hook.activated,
            quantizing=False,
        )
    return HookInfo(
        kind=type(hook).__name__,
        stage=stage,
        detail="",
        active=getattr(hook, "activated", True),
        quantizing=False,
    )


def describe_hooks(module: nn.Module) -> list[HookInfo]:
    """Report every hook attached to a module, in the order they will run.

    A hook that is both pre and post -- a low-rank branch is the one that matters -- is
    registered in both dictionaries and is reported once, as ``pre+post``.

    Args:
        module (`nn.Module`):
            The module, which is not descended into: hooks on its children belong to them.

    Returns:
        `list[HookInfo]`:
            One entry per hook.
    """
    described: list[HookInfo] = []
    seen: dict[int, int] = {}
    for stage, registry in (("pre", module._forward_pre_hooks), ("post", module._forward_hooks)):
        for hook in registry.values():
            index = seen.get(id(hook))
            if index is not None:
                described[index] = HookInfo(
                    kind=described[index].kind,
                    stage="pre+post",
                    detail=described[index].detail,
                    active=described[index].active,
                    quantizing=described[index].quantizing,
                )
                continue
            seen[id(hook)] = len(described)
            described.append(_describe_hook(hook, stage))
    return described


# endregion
# region description of what it costs


@dataclass
class Distribution:
    """A tensor summarised down to what will fit in a report.

    The moments and the bin counts are taken in one pass and the tensor is dropped, because a
    model's worth of activations does not fit anywhere.
    """

    count: int
    minimum: float
    maximum: float
    mean: float
    rms: float
    counts: list[int]
    lower: float
    upper: float

    @classmethod
    def of(cls, tensor: torch.Tensor, bins: int = 64) -> "Distribution":
        """Summarise a tensor.

        Args:
            tensor (`torch.Tensor`):
                The tensor, of any shape and any floating dtype.
            bins (`int`, *optional*, defaults to `64`):
                How many bins to divide its range into.

        Returns:
            `Distribution`:
                The summary.
        """
        flat = tensor.detach().reshape(-1).float()
        lower, upper = flat.min().item(), flat.max().item()
        if not (lower < upper):
            # A constant tensor -- an all-zero error is the common one, and the interesting one:
            # it means the quantizer left this tensor alone. Give it a bin so the report is not
            # a special case downstream.
            lower, upper = lower - 0.5, upper + 0.5
        counts = torch.histc(flat, bins=bins, min=lower, max=upper)
        return cls(
            count=flat.numel(),
            minimum=flat.min().item(),
            maximum=flat.max().item(),
            mean=flat.mean().item(),
            rms=flat.square().mean().sqrt().item(),
            counts=[int(count) for count in counts.tolist()],
            lower=lower,
            upper=upper,
        )


def _drawn(value: float) -> float:
    """Round to what a figure a hundred pixels tall can distinguish."""
    return float(f"{value:.4g}")


@dataclass
class ChannelProfile:
    """Per-channel magnitudes around one migration step -- the SVDQuant paper's own figure.

    The horizontal axis is the channel, in order. An outlier is a spike, and the channels beside
    it share its quantization scale: when the spike sets that scale, they sit below the smallest
    step and round to zero. Smoothing exists to flatten the activation curve by scaling the
    weight curve up; the low-rank branch exists to flatten what is left of the weight. Each
    profile holds the tensor before its step and as the quantizer received it, so it shows the
    step working or failing -- and the marks name the channels that were rounded away, which no
    whole-tensor number can.
    """

    channels: int
    """How many channels the tensor really has; the curves are pooled down to fewer points."""
    before: list[float]
    """Max magnitude per channel before the step: the raw input, or the smoothed weight."""
    after: list[float]
    """The same, for what the quantizer was actually given."""
    zeroed: list[list[float]]
    """``[channel, fraction, energy]`` per channel the quantizer mostly rounded to zero: which
    one, how much of it went, and how much of the tensor's energy it carried. The energy is what
    says whether anyone should care, and the index is what a skip rule can be written against."""

    @classmethod
    def of(
        cls,
        before: torch.Tensor,
        after: torch.Tensor,
        quantized: torch.Tensor,
        dim: int,
        points: int = 160,
    ) -> "ChannelProfile":
        """Profile one tensor's channels through one step.

        Args:
            before (`torch.Tensor`):
                The tensor before the step this profile is about.
            after (`torch.Tensor`):
                The tensor as the quantizer received it, of the same shape.
            quantized (`torch.Tensor`):
                What the quantizer made of that, of the same shape.
            dim (`int`):
                Which dimension indexes channels.
            points (`int`, *optional*, defaults to `160`):
                How many points each curve is pooled down to.

        Returns:
            `ChannelProfile`:
                The profile.
        """

        def channelled(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.detach().movedim(dim, 0).reshape(tensor.shape[dim], -1).float()

        raw, given, rounded = channelled(before), channelled(after), channelled(quantized)
        nonzero = given != 0
        zeroed = ((rounded == 0) & nonzero).sum(dim=1) / nonzero.sum(dim=1).clamp_min(1)
        energy = given.square().sum(dim=1)
        energy = energy / energy.sum().clamp_min(torch.finfo(torch.float32).tiny)
        lost = [
            [int(index), _drawn(float(zeroed[index])), _drawn(float(energy[index]))]
            for index in (zeroed > 0.5).nonzero().flatten().tolist()
        ]
        # The ones carrying energy first: they are the ones worth acting on.
        lost.sort(key=lambda entry: -entry[2])
        return cls(
            channels=raw.shape[0],
            before=_pooled(raw.abs().amax(dim=1), points),
            after=_pooled(given.abs().amax(dim=1), points),
            zeroed=lost[:8],
        )


def _pooled(magnitudes: torch.Tensor, points: int) -> list[float]:
    """Pool a per-channel curve down to what a figure can draw, keeping the maxima.

    Max rather than mean, because the outliers are the message: a mean over a stride holding one
    spike and fifty quiet channels reports a medium channel that does not exist.
    """
    count = magnitudes.numel()
    if count <= points:
        return [_drawn(value) for value in magnitudes.tolist()]
    edges = torch.linspace(0, count, points + 1).round().long().tolist()
    return [_drawn(float(magnitudes[a:b].max())) for a, b in zip(edges, edges[1:], strict=False) if b > a]


@dataclass
class Comparison:
    """How far a quantized tensor is from the one it stands in for."""

    rel_l2: float
    """``||quantized - reference|| / ||reference||``, the error the calibration minimises."""
    max_abs: float
    """The largest single error, which is what clipping shows up as."""
    cosine: float
    """Cosine similarity, which separates a scaling error from a shape error."""
    snr_db: float
    """The same as ``rel_l2`` in decibels, where the useful range is easier to read."""
    reference: Distribution
    """The values that were quantized."""
    error: Distribution
    """The errors made on them."""

    @classmethod
    def of(cls, quantized: torch.Tensor, reference: torch.Tensor, bins: int = 64) -> "Comparison":
        """Compare a quantized tensor against its reference.

        Args:
            quantized (`torch.Tensor`):
                The tensor as it now is.
            reference (`torch.Tensor`):
                The tensor it stands in for, of the same shape.
            bins (`int`, *optional*, defaults to `64`):
                How many bins to divide each distribution into.

        Returns:
            `Comparison`:
                The comparison.
        """
        quantized = quantized.detach().reshape(-1).float()
        reference = reference.detach().reshape(-1).float()
        error = quantized - reference
        reference_norm = reference.norm().item()
        error_norm = error.norm().item()
        rel_l2 = error_norm / reference_norm if reference_norm > 0 else float(error_norm > 0)
        denominator = reference_norm * quantized.norm().item()
        return cls(
            rel_l2=rel_l2,
            max_abs=error.abs().max().item(),
            cosine=(torch.dot(quantized, reference).item() / denominator) if denominator > 0 else 1.0,
            # -inf decibels is an exact match. It is the right answer and it does not serialise,
            # so it is clamped to a floor no real quantizer reaches.
            snr_db=-20.0 * torch.log10(torch.tensor(max(rel_l2, 1e-12))).item(),
            reference=Distribution.of(reference, bins=bins),
            error=Distribution.of(error, bins=bins),
        )


def _channels_dim(tensor: torch.Tensor) -> int:
    """Which axis of an activation indexes channels.

    Last for anything token-shaped, which is every module here; second for the four-dimensional
    case, where the layout is images and the channels sit in front of the spatial axes.
    """
    return 1 if tensor.ndim == 4 else -1


def _effective_weight(module: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """The stored weight plus whatever its low-rank branches add back.

    A branch is a second matrix applied to the same input and summed into the same output, so as
    far as the module's arithmetic goes it is part of the weight. Leaving it out reports the
    residual against the whole matrix, which measures how much was moved into the branch rather
    than anything quantization did.

    Args:
        module (`nn.Module`):
            The module, read for the branch hooks attached to it.
        weight (`torch.Tensor`):
            The weight as stored, already detached.

    Returns:
        `torch.Tensor`:
            The weight the module effectively applies.
    """
    flat = weight.view(weight.shape[0], -1)
    total = _branch_weight(module, flat)
    if total is None:
        return weight
    return (flat + total).view(weight.shape)


def _branch_weight(module: nn.Module, flat: torch.Tensor) -> torch.Tensor | None:
    """The dense matrix the module's low-rank branches add back, or `None` when there is none."""
    total = None
    seen: set[int] = set()
    for registry in (module._forward_pre_hooks, module._forward_hooks):
        for hook in registry.values():
            # A branch is pre and post at once, so it appears in both registries as one object.
            if not isinstance(hook, AccumBranchHook) or id(hook) in seen:
                continue
            seen.add(id(hook))
            branch = hook.branch
            if branch is None or not getattr(hook, "activated", False):
                continue
            dense = branch.get_effective_weight()
            if dense is None or dense.shape != flat.shape:
                continue
            # The branch scales its output, so the matrix it is equivalent to is scaled with it.
            dense = dense.to(device=flat.device, dtype=flat.dtype) * getattr(branch, "alpha", 1.0)
            total = dense if total is None else total + dense
    return total


@dataclass
class ModuleProbe:
    """Everything the probe learned about one module."""

    name: str
    key: str
    kind: str
    shape: list[int]
    hooks: list[HookInfo] = field(default_factory=list)
    weight: Comparison | None = None
    weight_profile: "ChannelProfile | None" = None
    input_profile: "ChannelProfile | None" = None
    input: Comparison | None = None
    output: Comparison | None = None
    note: str = ""

    @property
    def num_quantizing_hooks(self) -> int:
        """How many of the attached hooks are actually fake-quantizing this module."""
        return sum(1 for hook in self.hooks if hook.quantizing and hook.active)

    @property
    def weight_is_quantized(self) -> bool:
        """Whether the weight itself was replaced with a quantized one.

        Weight quantization is not a hook. The quantized weight is written into the module and the
        module is otherwise untouched, so a projection quantized to four bits with its activations
        left alone carries no hooks at all -- indistinguishable, by hook count, from one nothing
        was done to. Only the weight says which it is.
        """
        return self.weight is not None and self.weight.rel_l2 > 0

    @property
    def is_quantized(self) -> bool:
        """Whether anything about this module's arithmetic was quantized.

        Either of the two mechanisms counts. Hooks quantize the activations and add the low-rank
        branch; the weight is replaced in place. A module reached by neither is the one that ships
        in full precision, and it is the only one worth reporting as uncovered.
        """
        return self.num_quantizing_hooks > 0 or self.weight_is_quantized


# endregion


def _first_tensor(args: tp.Sequence[tp.Any], kwargs: dict[str, tp.Any]) -> torch.Tensor | None:
    """The tensor a module is being asked to transform, which is the first one it is given."""
    for value in list(args) + list(kwargs.values()):
        if torch.is_tensor(value) and value.is_floating_point():
            return value
    return None


class FakeQuantProbe:
    """Measure what fake quantization did, over one forward pass of the model.

    Used as a context manager: the capture hooks go on when it is entered, the model is run
    inside it, and the records are complete when it exits.

    Args:
        modules (`Sequence[tuple[str, str, nn.Module]]`):
            The ``(key, name, module)`` triples to probe, as ``named_key_modules`` yields them.
        orig_weights (`dict[str, torch.Tensor]`):
            The weights as they were before quantization, keyed ``f"{name}.weight"``. These are
            the reference, and they may live on the host: each is brought over for the module
            being measured and dropped again.
        bins (`int`, *optional*, defaults to `64`):
            How many bins each reported distribution is divided into.
    """

    def __init__(
        self,
        modules: tp.Sequence[tuple[str, str, nn.Module]],
        orig_weights: dict[str, torch.Tensor],
        *,
        bins: int = 64,
        dump_match: str = "",
        dump_dir: str = "",
    ) -> None:
        self.orig_weights = orig_weights
        self.bins = bins
        # What-if experiments need the actual tensors, and this is the one place the input, the
        # smoothed weight, and the branch all pass through together. Only named modules, because
        # a model's worth of these is tens of gigabytes.
        self._dump = re.compile(dump_match) if dump_match and dump_dir else None
        self._dump_dir = dump_dir
        self.records: dict[str, ModuleProbe] = {}
        self._modules = [(key, name, module) for key, name, module in modules]
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._raw: dict[int, tuple[tuple, dict, torch.Tensor | None]] = {}
        self._names: dict[int, tuple[str, str]] = {}
        self._busy = False
        self._reference_input: torch.Tensor | None = None

    # region installation

    def __enter__(self) -> "FakeQuantProbe":
        for key, name, module in self._modules:
            self._names[id(module)] = (key, name)
            self.records[name] = ModuleProbe(
                name=name,
                key=key,
                kind=type(module).__name__,
                shape=list(getattr(unwrap_weight_module(module), "weight", torch.empty(0)).shape),
                hooks=describe_hooks(module),
            )
            # The raw input has to be taken before the input quantizer rewrites it and the
            # output after the low-rank branch has added itself back, so these two go outside
            # every hook the quantization installed rather than in among them.
            self._handles.append(module.register_forward_pre_hook(self._before, prepend=True, with_kwargs=True))
            self._handles.append(module.register_forward_hook(self._after, prepend=False, with_kwargs=True))
        return self

    def __exit__(self, *exception: tp.Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._raw.clear()

    # endregion
    # region capture

    def _before(self, module: nn.Module, args: tuple, kwargs: dict) -> None:
        if self._busy:
            return None
        self._raw[id(module)] = (args, kwargs, _first_tensor(args, kwargs))
        return None

    def _after(self, module: nn.Module, args: tuple, kwargs: dict, output: tp.Any) -> None:
        if self._busy:
            # The reference forward. Nothing to measure, but this is the one place the input as
            # the module's arithmetic saw it can be read.
            self._reference_input = _first_tensor(args, kwargs)
            return None
        raw = self._raw.pop(id(module), None)
        record = self.records.get(self._names[id(module)][1])
        if raw is None or record is None:
            return None
        try:
            self._measure(module, record, raw, (args, kwargs), output)
        except Exception as error:  # noqa: BLE001 -- one unmeasurable module must not stop the pass
            record.note = f"{type(error).__name__}: {error}"
        return None

    # endregion
    # region measurement

    def _measure(
        self,
        module: nn.Module,
        record: ModuleProbe,
        raw: tuple[tuple, dict, torch.Tensor | None],
        effective: tuple[tuple, dict],
        output: tp.Any,
    ) -> None:
        raw_args, raw_kwargs, raw_input = raw
        weight = getattr(unwrap_weight_module(module), "weight", None)
        orig = self.orig_weights.get(f"{record.name}.weight")
        if weight is None or orig is None:
            record.note = "no original weight to compare against"
            return
        orig = orig.to(device=weight.device, dtype=weight.dtype)

        record.weight = Comparison.of(_effective_weight(module, weight.detach()), orig, bins=self.bins)
        if weight.ndim >= 2:
            # The paper's weight figure: the smoothed weight, and the residual the quantizer was
            # actually given once the low-rank split took its part, per input channel.
            stored = weight.detach().view(weight.shape[0], -1)
            orig_flat = orig.view(orig.shape[0], -1)
            branch = _branch_weight(module, stored)
            residual = orig_flat - branch if branch is not None else orig_flat
            record.weight_profile = ChannelProfile.of(orig_flat, residual, stored, dim=1)

        effective_input = _first_tensor(*effective)

        quantized_output = _first_tensor([output] if torch.is_tensor(output) else list(output or ()), {})
        if quantized_output is None:
            record.note = "the output is not a tensor"
            return
        self._reference_input = None
        reference = _first_tensor([self._reference(module, weight, orig, raw_args, raw_kwargs)], {})
        # Whatever the reference forward was handed, which is the input with the smoothing applied
        # and the quantizers off. Falling back to the raw input keeps a module with no non-quantizing
        # hook reading exactly as it did.
        reference_input = self._reference_input if self._reference_input is not None else raw_input
        if (
            reference_input is not None
            and effective_input is not None
            and reference_input.shape == effective_input.shape
        ):
            record.input = Comparison.of(effective_input, reference_input, bins=self.bins)
            if raw_input is not None and raw_input.shape == reference_input.shape and raw_input.ndim > 1:
                # The paper's input figure: raw against smoothed, and the marks are the channels
                # the quantizer then rounded away.
                record.input_profile = ChannelProfile.of(
                    raw_input, reference_input, effective_input, dim=_channels_dim(reference_input)
                )
            if self._dump is not None and self._dump.search(record.name) and weight.ndim >= 2:
                # Down here rather than beside the weight profile, because this module's own
                # smoothed input only exists once the reference forward has run. Where the dump
                # first sat it read the previous module's input and nobody noticed until the
                # shapes refused to multiply.
                self._dump_tensors(record.name, stored, orig_flat, branch, raw, reference_input)
        if reference is not None and reference.shape == quantized_output.shape:
            record.output = Comparison.of(quantized_output, reference, bins=self.bins)
        else:
            record.note = "the reference output does not match the quantized output in shape"

    def _dump_tensors(
        self,
        name: str,
        stored: torch.Tensor,
        orig: torch.Tensor,
        branch: torch.Tensor | None,
        raw: tuple[tuple, dict, torch.Tensor | None],
        smoothed: torch.Tensor | None,
    ) -> None:
        """Keep everything a what-if experiment on this module needs, on disk, once.

        Written by one rank -- every rank probes the same model on the same sample, so the others
        would only write the same file again.
        """
        if os.environ.get("RANK", "0") not in ("", "0"):
            return
        os.makedirs(self._dump_dir, exist_ok=True)
        payload = {
            "name": name,
            "stored_weight": stored.to("cpu"),
            "orig_weight": orig.to("cpu"),
            "branch": branch.to("cpu") if branch is not None else None,
            "raw_input": raw[2].to("cpu") if raw[2] is not None else None,
            "smoothed_input": smoothed.to("cpu") if smoothed is not None else None,
        }
        torch.save(payload, os.path.join(self._dump_dir, name.replace("/", "_") + ".pt"))

    def _reference(
        self,
        module: nn.Module,
        weight: nn.Parameter,
        orig: torch.Tensor,
        args: tuple,
        kwargs: dict,
    ) -> tp.Any:
        """Run the module as it was: original weight, no quantization, the input it was handed.

        Rebinding ``weight.data`` rather than writing through it is what keeps the quantized
        weight intact -- it is the same swap activation calibration performs, for the same reason.
        """
        held = weight.data
        weight.data = orig
        try:
            with self._paused(module):
                return module(*args, **kwargs)
        finally:
            weight.data = held

    @contextmanager
    def _paused(self, module: nn.Module) -> tp.Iterator[None]:
        """Silence the hooks that make the module fake-quantized, and only those.

        The quantization hooks are silenced by their own switch. This probe's are not hooks in
        that sense -- they are plain callbacks -- so they are silenced by the reentrancy flag,
        which also stops the reference forward from being measured as if it were a real one.

        What is left running is everything that belongs to the module rather than to the
        approximation of it. A smoothing hook divides the input by the same scale the weight was
        multiplied by, so silencing it would leave the reference off by that scale -- and the
        modules with the largest scales would be reported as the most broken.
        """
        silenced = [
            hook
            for registry in (module._forward_pre_hooks, module._forward_hooks)
            for hook in registry.values()
            if isinstance(hook, Hook) and hook.activated and _describe_hook(hook, "pre").quantizing
        ]
        for hook in silenced:
            hook.deactivate()
        self._busy = True
        try:
            yield
        finally:
            self._busy = False
            for hook in silenced:
                hook.activate()

    # endregion
