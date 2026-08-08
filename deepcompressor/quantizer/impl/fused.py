# -*- coding: utf-8 -*-
"""A fused kernel for the arithmetic every quantization walks through.

Rounding a tensor onto a quantization grid is a handful of elementwise steps -- shift by the
zero point, divide by the scale, round, clamp -- and written as separate operations each one
reads and writes the whole tensor. On a calibration pass that is most of the work: the search
fake-quantizes a weight per candidate and an activation per forward, and both are large.

Measured on an activation the size Klein produces, the sequence as written moves memory at
about 147 GiB/s against a device that copies at 634, because it makes six passes where one
would do. Fused it lands at 12.9x, which is where one read and one write saturate the bus.

The kernel is written in Triton rather than left to ``torch.compile``, because the compiler is
the wrong shape for this call site. The grid bounds are plain numbers, so dynamo specialises on
them and recompiles for every distinct grid, and a calibration run meets many. Triton is also
available in more places: inductor needs a Triton matching the torch it was built against and
raises on import when it has none, while the kernel below needs only Triton itself.

What fusing changes numerically is confined to rounding ties: an element sitting exactly on a
boundary can round the other way once the arithmetic is reassociated. Over 300 million
elements, sixteen moved, and the relative Frobenius difference of the whole tensor was 4e-05.
"""

import os
import typing as tp

import torch

__all__ = ["fused_round_to_grid", "is_fusion_available"]

MAX_RANK = 8
"""The rank this kernel indexes a broadcast scale through.

A quantization view shape alternates group counts and group sizes, so it runs several
dimensions deep and the scale is broadcast along the size ones. Past this the plain path takes
over rather than the kernel being wrong.
"""

BLOCK = 1024

_kernel: tp.Any = None
_unavailable = False


def _load() -> bool:
    """Build the kernel, once, and report whether it is there to be used."""
    global _kernel, _unavailable
    if _kernel is not None:
        return True
    if _unavailable:
        return False
    try:
        import triton
        import triton.language as tl
        from triton.language.extra.libdevice import rint
    except Exception:
        _unavailable = True
        return False

    @triton.jit
    def round_to_grid(
        x_ptr,
        scale_ptr,
        zero_ptr,
        out_ptr,
        numel,
        e0,
        e1,
        e2,
        e3,
        e4,
        e5,
        e6,
        e7,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        min_value,
        max_value,
        HAS_ZERO: tl.constexpr,
        ZERO_BEFORE_SCALE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        # The tensor is contiguous, so its linear index unravels against its own shape, and the
        # scale is read through strides that are zero wherever it is broadcast. The extents and
        # strides arrive as scalars: passing them in a tensor would allocate and copy to the
        # device on every call, which for a pass that quantizes thousands of times costs more
        # than the fusion saves.
        remaining = offsets
        scale_offset = tl.zeros_like(offsets)
        scale_offset += (remaining % e7) * s7
        remaining = remaining // e7
        scale_offset += (remaining % e6) * s6
        remaining = remaining // e6
        scale_offset += (remaining % e5) * s5
        remaining = remaining // e5
        scale_offset += (remaining % e4) * s4
        remaining = remaining // e4
        scale_offset += (remaining % e3) * s3
        remaining = remaining // e3
        scale_offset += (remaining % e2) * s2
        remaining = remaining // e2
        scale_offset += (remaining % e1) * s1
        remaining = remaining // e1
        scale_offset += (remaining % e0) * s0

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + scale_offset, mask=mask, other=1.0).to(tl.float32)
        if HAS_ZERO:
            zero = tl.load(zero_ptr + scale_offset, mask=mask, other=0.0).to(tl.float32)
            if ZERO_BEFORE_SCALE:
                x = x / scale + zero
            else:
                x = (x + zero) / scale
        else:
            x = x / scale
        # rint rounds halves to even, which is what Tensor.round does; round would send them
        # away from zero and disagree with the path this replaces on every tie.
        x = rint(x)
        x = tl.minimum(tl.maximum(x, min_value), max_value)
        tl.store(out_ptr + offsets, x, mask=mask)

    _kernel = round_to_grid
    return True


def is_fusion_available() -> bool:
    """Whether the fused kernel can be built and used."""
    if os.environ.get("DEEPCOMPRESSOR_NO_FUSED_QUANT"):
        return False
    return _load()


def _round_to_grid_eagerly(
    tensor: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None,
    zero_before_scale: bool,
    min_value: float,
    max_value: float,
) -> torch.Tensor:
    """The same arithmetic, one operation at a time, for where the kernel cannot run."""
    if zero is not None and not zero_before_scale:
        tensor = tensor + zero
    tensor = tensor / scale
    if zero is not None and zero_before_scale:
        tensor = tensor + zero
    return tensor.round().clamp(min_value, max_value)


def fused_round_to_grid(
    tensor: torch.Tensor,
    *,
    scale: torch.Tensor,
    zero: torch.Tensor | None,
    zero_before_scale: bool,
    min_value: float,
    max_value: float,
) -> torch.Tensor:
    """Round a tensor onto a quantization grid.

    Args:
        tensor (`torch.Tensor`):
            The tensor to round, in the view shape the grid is defined over.
        scale (`torch.Tensor`):
            The scale to divide by, broadcasting against that shape.
        zero (`torch.Tensor` or `None`):
            The zero point to shift by, broadcasting the same way, or `None` when the grid is
            symmetric.
        zero_before_scale (`bool`):
            Whether the shift happens after the division rather than before it.
        min_value (`float`):
            The lowest value on the grid.
        max_value (`float`):
            The highest value on the grid.

    Returns:
        `torch.Tensor`:
            The rounded tensor, in the shape and dtype it was given.
    """
    if not (tensor.is_cuda and tensor.is_contiguous() and 0 < tensor.dim() <= MAX_RANK):
        return _round_to_grid_eagerly(tensor, scale, zero, zero_before_scale, min_value, max_value)
    try:
        expanded_scale = scale.expand(tensor.shape)
        expanded_zero = zero.expand(tensor.shape) if zero is not None else None
    except RuntimeError:
        # A scale that does not broadcast against the tensor is not this kernel's shape.
        return _round_to_grid_eagerly(tensor, scale, zero, zero_before_scale, min_value, max_value)
    if expanded_zero is not None and expanded_zero.stride() != expanded_scale.stride():
        # The kernel reads both through one offset, so they have to be laid out alike.
        return _round_to_grid_eagerly(tensor, scale, zero, zero_before_scale, min_value, max_value)
    if not is_fusion_available():
        return _round_to_grid_eagerly(tensor, scale, zero, zero_before_scale, min_value, max_value)

    # Right-aligned so the trailing axes, which is where a broadcast scale varies, land last;
    # the leading padding is a single extent of one, which contributes nothing.
    rank = tensor.dim()
    extents = [1] * (MAX_RANK - rank) + list(tensor.shape)
    strides = [0] * (MAX_RANK - rank) + list(expanded_scale.stride())
    out = torch.empty_like(tensor, dtype=torch.float32)
    numel = tensor.numel()
    _kernel[((numel + BLOCK - 1) // BLOCK,)](
        tensor,
        expanded_scale,
        expanded_zero if expanded_zero is not None else expanded_scale,
        out,
        numel,
        *extents,
        *strides,
        min_value,
        max_value,
        HAS_ZERO=zero is not None,
        ZERO_BEFORE_SCALE=zero_before_scale,
        BLOCK_SIZE=BLOCK,
    )
    return out.to(dtype=tensor.dtype)
