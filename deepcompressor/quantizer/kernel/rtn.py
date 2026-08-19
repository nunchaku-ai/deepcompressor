# -*- coding: utf-8 -*-
"""Round-to-nearest (RTN) quantization module."""

import torch

from ...data.dtype import QuantDataType
from ...data.range import QuantRange
from ...data.zero import ZeroPointDomain
from ..config.kernel import BaseQuantKernel
from ..impl.fused import fused_round_to_grid
from ..impl.simple import simple_quantize

__all__ = ["QuantRtnKernel", "rtn_quantize"]


class QuantRtnKernel(BaseQuantKernel):
    """Round-to-nearest (RTN) Quantization kernel."""

    def quantize(
        self,
        tensor: torch.Tensor,
        *,
        view_shape: torch.Size,
        quant_dtype: QuantDataType,
        zero_domain: ZeroPointDomain | None,
        scale: torch.Tensor,
        zero: torch.Tensor,
        quant_range: QuantRange | None = None,
        round_delta: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Quantize the tensor.

        Args:
            tensor (`torch.Tensor`):
                The tensor to quantize.
            view_shape (`torch.Size`):
                The view shape when quantizing the tensor.
            quant_dtype (`QuantDataType`):
                The quantization data type.
            zero_domain (`ZeroPointDomain` or `None`):
                The zero point domain.
            scale (`torch.Tensor`):
                The scale tensor.
            zero (`torch.Tensor`):
                The zero point tensor.
            quant_range (`QuantRange` or `None`, *optional*, defaults to `None`):
                The quantization range.
            round_delta (`torch.Tensor` or `None`, *optional*, defaults to `None`):
                The rounding delta.
            **kwargs: Other keyword arguments.

        Returns:
            `torch.Tensor`:
                The quantized tensor in the shape of ``view_shape``.
        """
        return rtn_quantize(
            tensor,
            view_shape=view_shape,
            quant_dtype=quant_dtype,
            zero_domain=zero_domain,
            scale=scale,
            zero=zero,
            quant_range=quant_range,
            round_delta=round_delta,
        )


def rtn_quantize(
    tensor: torch.Tensor,
    *,
    view_shape: torch.Size,
    quant_dtype: QuantDataType,
    zero_domain: ZeroPointDomain | None,
    scale: torch.Tensor,
    zero: torch.Tensor,
    quant_range: QuantRange | None = None,
    round_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize the tensor using the RTN quantization kernel.

    Args:
        tensor (`torch.Tensor`):
            The tensor to quantize.
        view_shape (`torch.Size`):
            The view shape when quantizing the tensor.
        quant_dtype (`QuantDataType`):
            The quantization data type.
        zero_domain (`ZeroPointDomain` or `None`):
            The zero point domain.
        scale (`torch.Tensor`):
            The scale tensor.
        zero (`torch.Tensor`):
            The zero point tensor.
        quant_range (`QuantRange` or `None`, *optional*, defaults to `None`):
            The quantization range.
        round_delta (`torch.Tensor` or `None`, *optional*, defaults to `None`):
            The rounding delta.

    Returns:
        `torch.Tensor`:
            The quantized tensor in the shape of ``view_shape``.
    """
    qtensor = tensor.view(view_shape)
    round_delta = round_delta.view(view_shape) if round_delta is not None else None
    fused = _fusable_grid(
        qtensor, quant_dtype=quant_dtype, zero_domain=zero_domain, quant_range=quant_range, round_delta=round_delta
    )
    if fused is not None:
        # The whole sequence is elementwise, and separately it reads and writes the tensor once
        # per step; as one kernel it reads and writes it once. See `impl.fused`.
        min_value, max_value = fused
        return fused_round_to_grid(
            qtensor,
            scale=scale,
            zero=zero if zero_domain is not None else None,
            zero_before_scale=zero_domain == ZeroPointDomain.PreScale,
            min_value=min_value,
            max_value=max_value,
        )
    if zero_domain == ZeroPointDomain.PostScale:
        qtensor = qtensor.add_(zero)
    qtensor = qtensor.div(scale)
    if zero_domain == ZeroPointDomain.PreScale:
        qtensor = qtensor.add_(zero)
    qtensor = simple_quantize(
        qtensor,
        quant_dtype=quant_dtype,
        has_zero_point=zero_domain is not None,
        quant_range=quant_range,
        round_delta=round_delta,
    )
    return qtensor


def _fusable_grid(
    tensor: torch.Tensor,
    *,
    quant_dtype: QuantDataType,
    zero_domain: ZeroPointDomain | None,
    quant_range: QuantRange | None,
    round_delta: torch.Tensor | None,
) -> tuple[float, float] | None:
    """The grid bounds when this quantization is plain rounding, `None` when it is not.

    Only the integer grid is a shift, a division, a round and a clamp. An exponent grid takes
    a logarithm, a floating-point grid rounds to a data type's own representable values, and a
    learned rounding delta replaces the rounding itself; none of those is the same arithmetic,
    so they keep the path they had. So does a tensor that carries gradient, whose rounding goes
    through a straight-through estimator.
    """
    if not isinstance(quant_dtype, QuantDataType) or round_delta is not None or tensor.requires_grad:
        return None
    if quant_dtype.is_exponent or quant_dtype.is_float_point:
        return None
    grid = QuantRange.construct(quant_dtype, has_zero_point=zero_domain is not None, quant_range=quant_range)
    if grid.min is None or grid.max is None:
        return None
    return float(grid.min), float(grid.max)
