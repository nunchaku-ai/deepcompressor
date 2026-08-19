# -*- coding: utf-8 -*-
"""Keeping the model on the host and one block at a time on the device.

Post-training quantization walks a model a block at a time. The calibration pass replays
each block on the one before it -- ``recomputes`` is false for every transformer block and
``use_prev_layer_outputs`` is true for all but the first -- and the quantization of a block
reads nothing outside it: a smoothing scale is only ever divided out of a module in the same
block, and a weight is quantized from its own cached input. So the parameters that have to
be on the device at any moment are one block's, not the model's.

Nothing exploited that. The whole model was moved to the device and stayed there, which caps
the model that can be quantized at what fits on one GPU -- and no amount of task parallelism
lifts that cap, because every rank holds its own full copy.

Streaming costs little. A block's parameters move to the device in well under the time the
block takes to run on a calibration batch, so with the residency held across a whole layer
visit the transfer is paid once per block per pass and is small beside the forwards.

What it buys, measured: Klein-9B truncated to 5.6B parameters, against a device budget capped
at 8.56 GiB, runs out of memory without this at a peak of 8.41 GiB and completes with it at a
peak of 5.60 GiB.

What it costs, measured: the results are not bit-identical to a resident run, and cannot be.
Moving a block allocates it afresh, so its alignment differs and cuBLAS may pick a different
algorithm and sum in a different order. The cached activations come out identical, and so do
the candidates the smoothing search picks in twenty-one groups out of twenty-two; in the
twenty-second a pair of near-tied candidates swap places, because the objective itself moves by
up to 1.5% under that arithmetic noise while the two candidates sit 0.15% apart. Comparing the
resulting weights makes that look far worse than it is -- one module came out 17.6% further
from its original weight -- but weight distance is not what the search minimises. By the
objective it does minimise, the two runs land on equally good answers.

The one thing that makes this delicate is that ``Module.to`` does not move everything a block
owns. A low-rank branch is attached by ``as_hook().register(module)``, which registers a
forward hook holding the branch; the branch is never a child module, so a plain ``.to`` would
leave it behind on the device it was built on. It cannot be made a child either -- that would
add keys to ``state_dict`` and break both checkpoint loading and the Nunchaku export -- so
moving a block means moving what its hooks own as well, which is what this module does.
"""

import typing as tp
from contextlib import contextmanager

import torch
import torch.nn as nn

__all__ = ["ModuleResidency", "iter_hook_owned_modules", "move_module"]


def iter_hook_owned_modules(module: nn.Module) -> tp.Iterator[nn.Module]:
    """Yield the modules a module's forward hooks own, which ``Module.to`` does not reach.

    A hook that carries parameters -- a low-rank branch is the one that outlives calibration
    -- holds them as a plain attribute of the hook object, so they belong to the module in
    every sense except the one ``.to`` understands.

    Args:
        module (`nn.Module`):
            The module, whose descendants are searched as well.

    Yields:
        Modules reachable only through hooks, each once.
    """
    seen: set[int] = set()
    for submodule in module.modules():
        for hooks in (submodule._forward_pre_hooks, submodule._forward_hooks):
            for hook in hooks.values():
                for owned in vars(hook).values() if hasattr(hook, "__dict__") else ():
                    if not isinstance(owned, nn.Module) or id(owned) in seen:
                        continue
                    seen.add(id(owned))
                    yield owned


def move_module(module: nn.Module, device: torch.device | str) -> nn.Module:
    """Move a module and everything its hooks own to a device.

    Args:
        module (`nn.Module`):
            The module to move.
        device (`torch.device` or `str`):
            The destination.

    Returns:
        `nn.Module`:
            The module.
    """
    # Residency moves are infrastructure, not model semantics: a graph probe tracing the
    # forward must not see them as operators, or a streamed model gets a different graph
    # fingerprint than the same model resident.
    with torch._C.DisableTorchFunction():
        module.to(device=device)
        for owned in iter_hook_owned_modules(module):
            owned.to(device=device)
    return module


def module_device(module: nn.Module) -> torch.device | None:
    """Report where a module's parameters are, or `None` if it has none."""
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return None


class ModuleResidency:
    """Hold the model on the host and bring modules to the device as they are needed.

    A held module stays on the device until it is released, so a calibration pass that visits
    a block once and runs it over every cached batch pays the transfer once. Releasing moves
    the module back, which is what keeps the quantized weights -- the pass replaces them in
    place while the block is held.

    Disabled, every method is a no-op, so the calling code does not branch on whether
    streaming is on.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        enabled: bool = True,
        host: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.host = torch.device(host)
        self.enabled = bool(enabled) and self.device.type != self.host.type
        self._held: dict[int, tuple[nn.Module, torch.device]] = {}

    def acquire(self, module: nn.Module) -> nn.Module:
        """Bring a module to the device and keep it there until it is released."""
        if not self.enabled or module is None:
            return module
        key = id(module)
        if key not in self._held:
            # Where it was is where it goes back to. A model being streamed keeps only its
            # blocks on the host -- the embeddings and the output head are moved to the device
            # once and every pass needs them there -- and a pass whose layers include one of
            # those would otherwise send it to the host and leave the next pass without it.
            origin = module_device(module) or self.host
            move_module(module, self.device)
            self._held[key] = (module, origin)
        return module

    def release(self, module: nn.Module) -> nn.Module:
        """Send a module back where it came from, keeping whatever the visit changed in it."""
        if not self.enabled or module is None:
            return module
        held = self._held.pop(id(module), None)
        if held is not None:
            _module, origin = held
            if origin != self.device:
                move_module(module, origin)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        return module

    def release_all(self) -> None:
        """Send every held module back where it came from."""
        for module, _origin in list(self._held.values()):
            self.release(module)

    @contextmanager
    def streaming(self, modules: tp.Sequence[nn.Module]) -> tp.Iterator[None]:
        """Bring each of these modules in as it is called and send it back when it returns.

        This is for the pass that runs the whole model rather than one block: the blocks are
        called in order, so at any moment only the one running has to be resident. It costs a
        transfer per module per forward, which is why the per-layer passes hold instead.

        A module already held when this starts is left resident and untouched, so a caller
        can pin whatever it wants to keep. Every other module goes back to wherever it was
        when this started, which is not always the host: a model may keep some of these on
        the device deliberately.

        Args:
            modules (`Sequence[nn.Module]`):
                The modules to stream, in any order.
        """
        if not self.enabled:
            yield
            return
        handles: list[torch.utils.hooks.RemovableHandle] = []
        streamed = [module for module in modules if id(module) not in self._held]
        origins = {id(module): module_device(module) or self.host for module in streamed}

        def enter(module: nn.Module, args: tuple, kwargs: dict) -> None:
            move_module(module, self.device)
            return None

        def leave(module: nn.Module, args: tuple, kwargs: dict, output: tp.Any) -> None:
            move_module(module, origins[id(module)])
            return None

        try:
            for module in streamed:
                # The block has to arrive before anything else touches it and leave after
                # everything else is done with it, so these bracket the other hooks rather
                # than taking their turn among them.
                handles.append(module.register_forward_pre_hook(enter, prepend=True, with_kwargs=True))
                handles.append(module.register_forward_hook(leave, prepend=False, with_kwargs=True))
            yield
        finally:
            for handle in handles:
                handle.remove()
            for module in streamed:
                move_module(module, origins[id(module)])
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    @contextmanager
    def held(self, module: nn.Module) -> tp.Iterator[nn.Module]:
        """Hold a module on the device for the duration of a visit.

        A module that was already resident when the visit started is left where it is: the
        pre- and post-modules are small enough to stay, and releasing one this context did
        not bring in would move it out from under whoever did.
        """
        already = self.enabled and id(module) in self._held
        try:
            yield self.acquire(module)
        finally:
            if not already:
                self.release(module)
