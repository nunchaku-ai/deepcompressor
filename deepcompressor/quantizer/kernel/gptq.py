# -*- coding: utf-8 -*-
"""GPTQ Quantization kernel."""

import gc
import math
from dataclasses import dataclass

import torch
from omniconfig import configclass

from ...data.cache import TensorCache
from ...data.dtype import QuantDataType
from ...data.range import QuantRange, RangeBound
from ...data.zero import ZeroPointDomain
from ...utils import tools
from ...utils.common import num2str
from ..config.kernel import BaseQuantKernel, BaseQuantKernelConfig
from ..impl.simple import simple_quantize

__all__ = ["gptq_quantize"]


@configclass
@dataclass
class QuantGptqConfig(BaseQuantKernelConfig):
    """Configuration for GPTQ quantization.

    Args:
        damp_percentage (`float`, *optional*, defaults to `0.01`):
            The percentage of damping.
        block_size (`int`, *optional*, defaults to `128`):
            The block size of the GPTQ quantization.
        num_inv_tries (`int`, *optional*, defaults to `200`):
            The number of tries for the inverse.
        hessian_block_size (`int`, *optional*, defaults to `-1`):
            The block size when calculing the Hessian.
    """

    damp_percentage: float = 0.01
    block_size: int = 128
    num_inv_tries: int = 200
    hessian_block_size: int = -1

    @property
    def name(self) -> str:
        return "GPTQ"

    def build(self) -> "QuantGptqKernel":
        return QuantGptqKernel(self)

    def generate_dirnames(self, *, prefix: str = "", **kwargs) -> list[str]:
        """Generate the directory names of the configuration.

        Args:
            prefix (`str`, *optional*, defaults to `""`):
                The prefix for the directory names.

        Returns:
            `list[str]`:
                The directory names.
        """
        name = f"gptq.d{num2str(self.damp_percentage)}.b{num2str(self.block_size)}"
        return [f"{prefix}.{name}" if prefix else name]


class QuantGptqKernel(BaseQuantKernel):
    def __init__(self, config: "QuantGptqConfig"):
        self.config = config

    def quantize(
        self,
        tensor: torch.Tensor,
        *,
        view_shape: torch.Size,
        quant_dtype: QuantDataType,
        zero_domain: ZeroPointDomain | None,
        scale: torch.Tensor,
        zero: torch.Tensor,
        inputs: TensorCache,
        quant_range: QuantRange | None = None,
        range_bound: RangeBound | None = None,
        row_groups: slice | None = None,
        row_shard: tuple[int, int] | None = None,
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
            inputs (`TensorCache`):
                The input activations.
            quant_range (`QuantRange` or `None`, *optional*, defaults to `None`):
                The quantization range.
            range_bound (`RangeBound` or `None`, *optional*, defaults to `None`):
                The range bound.
            **kwargs: Other keyword arguments.

        Returns:
            `torch.Tensor`:
                The quantized tensor in the shape of ``view_shape``.
        """
        assert not tensor.requires_grad, "tensor must not require gradient."
        assert not scale.data.requires_grad, "scale must not require gradient."
        assert not zero.data.requires_grad, "zero must not require gradient."
        return gptq_quantize(
            tensor,
            view_shape=view_shape,
            quant_dtype=quant_dtype,
            zero_domain=zero_domain,
            scale=scale,
            zero=zero,
            gptq_config=self.config,
            inputs=inputs,
            quant_range=quant_range,
            range_bound=range_bound,
            row_groups=row_groups,
            row_shard=row_shard,
        )


def _column_regrouping(view_shape: torch.Size, device: torch.device) -> torch.Tensor | None:
    """Where each of the weight's regrouped columns sits in the natural unfolded order.

    The weight's column axis is permuted from ``(#g1, gs1, #g2, gs2, ...)`` to
    ``(#g1, #g2, ..., gs1, gs2, ...)``. Anything indexed by the original order -- the Hessian, and
    with it the importance ranking and the dead-column mask -- has to be permuted the same way.

    Args:
        view_shape (`torch.Size`):
            The grouped view of the weight, rows first.
        device (`torch.device`):
            Where to build the index.

    Returns:
        `torch.Tensor` or `None`:
            The permutation, or `None` when it is the identity -- which it is for every weight
            with a single column dimension, so a linear layer pays nothing for this.
    """
    column_shape = view_shape[2:]
    if len(column_shape) <= 2:
        return None
    order = (*range(0, len(column_shape), 2), *range(1, len(column_shape), 2))
    natural = torch.arange(column_shape.numel(), device=device).view(column_shape)
    return natural.permute(order).reshape(-1)


@torch.no_grad()
def gptq_quantize(  # noqa: C901
    tensor: torch.Tensor,
    *,
    view_shape: torch.Size,
    quant_dtype: QuantDataType,
    zero_domain: ZeroPointDomain | None,
    scale: torch.Tensor,
    zero: torch.Tensor,
    gptq_config: QuantGptqConfig,
    inputs: TensorCache,
    quant_range: QuantRange | None = None,
    range_bound: RangeBound | None = None,
    row_groups: slice | None = None,
    row_shard: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Quantize the tensor using the GPTQ quantization kernel.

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
        inputs (`TensorCache`):
            The input activations.
        quant_range (`QuantRange` or `None`, *optional*, defaults to `None`):
            The quantization range.
        range_bound (`RangeBound` or `None`, *optional*, defaults to `None`):
            The range bound.
        row_groups (`slice` or `None`, *optional*, defaults to `None`):
            Which of the weight's output row groups to quantize, or all of them.

            The elimination runs along the input dimension, and the error of a column is
            propagated into every column after it -- so that axis cannot be divided. The output
            dimension can: the Cholesky factor is built from the inputs alone and is read-only
            here, and the per-column update is an outer product of a per-row error against one
            shared row of that factor. No row reads another row, so quantizing a slice of them
            gives exactly what quantizing all of them would have given for those rows.

            That is what lets one weight be spread over several ranks. A block whose feed-forward
            is half its weight bounds the whole block at about twice the serial time no matter how
            many ranks it is given, because the largest module is one rank's serial work; splitting
            that module by rows removes the bound. The Cholesky is recomputed per slice rather than
            shared, which costs nothing in wall time because the slices run at the same moment.

        row_shard (`tuple[int, int]` or `None`, *optional*, defaults to `None`):
            ``(rank, world_size)``, as an alternative to naming the rows outright. The grouping is
            known here and not by the caller, so the split is worked out here -- identically on
            every rank, which is what lets the pieces be exchanged without also exchanging the
            boundaries.

    Returns:
        `torch.Tensor`:
            The quantized tensor in the shape of ``view_shape``, or of this rank's share of it.
    """
    view_tensor = tensor.view(view_shape)
    view_shape = view_tensor.shape  # remove any -1 in the view_shape
    # region step 1: reshape the tensor to (#g0 * gs0, #g1 * #g2 * ... * gs1 * gs2, ...)
    len_view_shape = len(view_shape)
    # view_tensor: (#g0, gs0, #g1, gs1, #g2, gs2, ...) -> (#g0, gs0, #g1, #g2, ..., gs1, gs2, ...)
    reshaped_tensor = view_tensor.permute(0, 1, *range(2, len_view_shape, 2), *range(3, len_view_shape, 2))
    # reshaped_tensor: (#g0 * gs0, #g1 * #g2 * ... * gs1 * gs2 * ...)
    reshaped_tensor = reshaped_tensor.reshape(view_shape[0] * view_shape[1], -1)
    num_row_groups, num_column_groups = view_shape[0], view_shape[2::2].numel()
    row_group_size, column_group_size = view_shape[1], view_shape[3::2].numel()
    num_rows, num_columns = reshaped_tensor.shape
    reshaped_scale = scale.view(num_row_groups, 1, num_column_groups)
    zero_is_number = isinstance(zero, (int, float)) or zero.numel() == 1
    reshaped_zero = zero if zero_is_number else zero.view(num_row_groups, 1, num_column_groups)
    # endregion
    # region step 2: get Hessian matrix
    hessian = torch.zeros((num_columns, num_columns), device=view_tensor.device, dtype=view_tensor.dtype)
    for x in inputs.data:
        x: torch.Tensor = inputs.reshape(x.view(-1, *x.shape[inputs.channels_dim :]))
        if gptq_config.hessian_block_size > 0 and x.shape[0] > gptq_config.hessian_block_size:
            for b in range(0, x.shape[0], gptq_config.hessian_block_size):
                _x = x[b : min(b + gptq_config.hessian_block_size, x.shape[0])]
                _x = math.sqrt(2 / inputs.num_samples) * _x.to(device=view_tensor.device, dtype=view_tensor.dtype)
                hessian += torch.matmul(_x.t(), _x)
        else:
            x = math.sqrt(2 / inputs.num_samples) * x.to(device=view_tensor.device, dtype=view_tensor.dtype)
            hessian += torch.matmul(x.t(), x)
    # The inputs were never regrouped, so the Hessian is still in natural column order while the
    # weight is in grouped order. Reorder it to match before anything reads the two together.
    regroup = _column_regrouping(view_shape, hessian.device)
    if regroup is not None:
        hessian = hessian[regroup][:, regroup]
    dead = hessian.diagonal() == 0
    hessian[dead, dead] = 1
    reshaped_tensor[:, dead] = 0
    del x, inputs, dead
    gc.collect()
    torch.cuda.empty_cache()
    # endregion
    # region step 3: permute the Hessian matrix
    importance = torch.diag(hessian)  # (#g1 * #g2 * ... * gs1 * gs2 * ..., )
    permute = torch.argsort(importance, descending=True)
    hessian = hessian[permute][:, permute]
    reshaped_tensor = reshaped_tensor[:, permute]
    inverse_permute = torch.argsort(permute)
    del importance
    # endregion
    # region step 4: apply dampening to avoid numerical instability
    hessian_diag = hessian.diagonal()
    hessian_diag_mean = hessian_diag.mean()
    hessian_diag += gptq_config.damp_percentage * hessian_diag_mean
    # endregion
    # region step 5: get the inverse of the Hessian matrix
    stable_inv, num_inv_tries = False, 0
    while (not stable_inv) and num_inv_tries < gptq_config.num_inv_tries:
        num_inv_tries += 1
        try:
            hessian_inv = torch.linalg.cholesky(hessian)
            hessian_inv = torch.cholesky_inverse(hessian_inv)
            hessian_inv = torch.linalg.cholesky(hessian_inv, upper=True)
        except RuntimeError:
            hessian_diag += (gptq_config.damp_percentage * 0.1) * hessian_diag_mean
            continue
        stable_inv = True
    if num_inv_tries > 1:
        logger = tools.logging.getLogger(f"{__name__}.GPTQ")
        logger.debug("        - Hessian is not stable %s %d tries.", "until" if stable_inv else "after", num_inv_tries)
    assert not hessian_inv.isinf().any(), "Inverse of Hessian matrix contains Inf."
    assert not hessian_inv.isnan().any(), "Inverse of Hessian matrix contains NaN."
    del hessian, hessian_diag, hessian_diag_mean, num_inv_tries
    # endregion
    # region step 6: quantize the tensor
    if row_shard is not None:
        # The caller says which rank it is; the grouping is known here and nowhere else, so the
        # split is worked out here too. Contiguous, remainder to the earlier ranks, and computed
        # identically on every rank so the pieces line up without being exchanged.
        assert row_groups is None, "give either a row slice or a shard, not both"
        _rank, _world = row_shard
        _base, _extra = divmod(num_row_groups, _world)
        _start = _rank * _base + min(_rank, _extra)
        row_groups = slice(_start, _start + _base + (1 if _rank < _extra else 0))
    if row_groups is not None:
        # Narrowed here because this is where the row axis is one dimension: the tensor is
        # (#g0 * gs0, columns) and the scale is (#g0, 1, groups), so a slice of row groups is a
        # slice of the first dimension of each -- taken together so they stay in step.
        first, last, _ = row_groups.indices(num_row_groups)
        reshaped_tensor = reshaped_tensor[first * row_group_size : last * row_group_size]
        reshaped_scale = reshaped_scale[first:last]
        if not zero_is_number:
            reshaped_zero = reshaped_zero[first:last]
        num_row_groups = last - first
        # The shape the result is folded back into names the row-group count, so it has to be
        # narrowed with everything else or the fold at the end reads a count that no longer holds.
        view_shape = torch.Size((num_row_groups,) + tuple(view_shape[1:]))
    qtensor = torch.zeros_like(reshaped_tensor)
    for c_start in range(0, num_columns, gptq_config.block_size):
        c_end = min(c_start + gptq_config.block_size, num_columns)
        block_tensor = reshaped_tensor[:, c_start:c_end].clone()
        block_qtensor = qtensor[:, c_start:c_end]
        block_hessian_inv = hessian_inv[c_start:c_end, c_start:c_end]
        block_error = torch.zeros_like(block_tensor)
        for _c in range(c_end - c_start):
            c = c_start + _c
            column = block_tensor[:, _c]  # (#g0 * gs0, )
            pos_diag = block_hessian_inv[_c, _c]
            column_group_index = permute[c] // column_group_size
            column_scale = reshaped_scale[:, :, column_group_index]  # (#g0, 1)
            column_zero = reshaped_zero if zero_is_number else reshaped_zero[:, :, column_group_index]
            qcolumn = column.view(num_row_groups, row_group_size).clone()  # (#g0, gs0)
            if range_bound is not None and range_bound.is_set():
                qcolumn = qcolumn.clamp_(min=range_bound.min, max=range_bound.max)
            if zero_domain == ZeroPointDomain.PostScale:
                qcolumn = qcolumn.add_(column_zero)
            qcolumn = qcolumn.div_(column_scale)
            if zero_domain == ZeroPointDomain.PreScale:
                qcolumn = qcolumn.add_(column_zero)
            qcolumn = simple_quantize(
                qcolumn, quant_dtype=quant_dtype, has_zero_point=zero_domain is not None, quant_range=quant_range
            )
            block_qtensor[:, _c] = qcolumn.view(-1)  # ! copy the quantized column
            if zero_domain == ZeroPointDomain.PreScale:
                qcolumn = qcolumn.sub_(column_zero)
            qcolumn = qcolumn.mul_(column_scale)
            if zero_domain == ZeroPointDomain.PostScale:
                qcolumn = qcolumn.sub_(column_zero)
            column_error = column.sub_(qcolumn.view(column.shape)).div_(pos_diag)
            block_error[:, _c] = column_error.view(-1)
            block_tensor[:, _c:] -= column_error.view(-1, 1).matmul(block_hessian_inv[_c, _c:].view(1, -1))
        reshaped_tensor[:, c_end:] -= block_error.matmul(hessian_inv[c_start:c_end, c_end:])
    qtensor = qtensor[:, inverse_permute]
    # endregion
    # region step 7: reshape the tensor back to (#g0, gs0, #g1, gs1, #g2, gs2, ...)
    _view_shape = view_shape[:2] + view_shape[2::2] + view_shape[3::2]
    # qtensor: (#g0 * gs0, #g1 * #g2 * ... * gs1 * gs2, ...) -> (#g0, gs0, #g1, #g2, ..., gs1, gs2, ...)
    qtensor = qtensor.reshape(_view_shape)
    # qtensor: (#g0, gs0, #g1, #g2, ..., gs1, gs2, ...) -> (#g0, gs0, #g1, gs1, #g2, gs2, ...)
    permute_dims = [0, 1]
    for i in range(1, len_view_shape // 2):
        permute_dims.append(1 + i)
        permute_dims.append(len_view_shape // 2 + i)
    qtensor = qtensor.permute(*permute_dims).reshape(view_shape).contiguous()
    # endregion
    assert not qtensor.isnan().any(), "GPTQ Quantized tensor contains NaN."
    assert not qtensor.isinf().any(), "GPTQ Quantized tensor contains Inf."
    return qtensor
