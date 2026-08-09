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

import typing as tp
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn as nn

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


def _describe_hook(hook: tp.Any, stage: str) -> HookInfo:
    """Say what a single registered callback is."""
    if isinstance(hook, ProcessHook):
        is_output = hook.post and not hook.pre
        processor = hook.processor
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


@dataclass
class ModuleProbe:
    """Everything the probe learned about one module."""

    name: str
    key: str
    kind: str
    shape: list[int]
    hooks: list[HookInfo] = field(default_factory=list)
    weight: Comparison | None = None
    input: Comparison | None = None
    output: Comparison | None = None
    note: str = ""

    @property
    def num_quantizing_hooks(self) -> int:
        """How many of the attached hooks are actually fake-quantizing this module."""
        return sum(1 for hook in self.hooks if hook.quantizing and hook.active)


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
    ) -> None:
        self.orig_weights = orig_weights
        self.bins = bins
        self.records: dict[str, ModuleProbe] = {}
        self._modules = [(key, name, module) for key, name, module in modules]
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._raw: dict[int, tuple[tuple, dict, torch.Tensor | None]] = {}
        self._names: dict[int, tuple[str, str]] = {}
        self._busy = False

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

        record.weight = Comparison.of(weight.detach(), orig, bins=self.bins)

        effective_input = _first_tensor(*effective)
        if raw_input is not None and effective_input is not None and raw_input.shape == effective_input.shape:
            record.input = Comparison.of(effective_input, raw_input, bins=self.bins)

        quantized_output = _first_tensor([output] if torch.is_tensor(output) else list(output or ()), {})
        if quantized_output is None:
            record.note = "the output is not a tensor"
            return
        reference = _first_tensor([self._reference(module, weight, orig, raw_args, raw_kwargs)], {})
        if reference is not None and reference.shape == quantized_output.shape:
            record.output = Comparison.of(quantized_output, reference, bins=self.bins)
        else:
            record.note = "the reference output does not match the quantized output in shape"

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
        """Silence every hook on a module, including this probe's own, for one forward.

        The quantization hooks are silenced by their own switch. This probe's are not hooks in
        that sense -- they are plain callbacks -- so they are silenced by the reentrancy flag,
        which also stops the reference forward from being measured as if it were a real one.
        """
        silenced = [
            hook
            for registry in (module._forward_pre_hooks, module._forward_hooks)
            for hook in registry.values()
            if isinstance(hook, Hook) and hook.activated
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
