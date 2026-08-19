# -*- coding: utf-8 -*-
"""Concat Linear Module."""

import torch
import torch.nn as nn

__all__ = ["ConcatLinear", "FusedQKVLinear", "FusedSwiGLUFeedForward", "SplitOutputLinear", "ShiftedLinear"]


class FusedQKVLinear(nn.Linear):
    """A single projection formed by concatenating unequal-width Q/K/V projections."""

    def __init__(self, in_features: int, out_features_list: list[int], bias: bool = True, device=None, dtype=None):
        assert len(out_features_list) in (2, 3)
        self.out_features_list = tuple(out_features_list)
        super().__init__(in_features, sum(out_features_list), bias=bias, device=device, dtype=dtype)

    def split_outputs(self, output: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return output.split(self.out_features_list, dim=-1)

    @classmethod
    def from_linears(cls, linears: list[nn.Linear]) -> "FusedQKVLinear":
        assert len(linears) in (2, 3)
        in_features = linears[0].in_features
        assert all(linear.in_features == in_features for linear in linears)
        assert all((linear.bias is None) == (linears[0].bias is None) for linear in linears)
        fused = cls(
            in_features,
            [linear.out_features for linear in linears],
            bias=linears[0].bias is not None,
            device=linears[0].weight.device,
            dtype=linears[0].weight.dtype,
        )
        with torch.no_grad():
            fused.weight.copy_(torch.cat([linear.weight for linear in linears], dim=0))
            if fused.bias is not None:
                fused.bias.copy_(torch.cat([linear.bias for linear in linears], dim=0))
        return fused


class FusedSwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward with its two input projections fused along output channels."""

    def __init__(
        self,
        linear_1: nn.Linear,
        linear_2: nn.Linear,
        linear_3: nn.Linear,
        activation,
    ) -> None:
        super().__init__()
        assert linear_1.in_features == linear_3.in_features
        assert linear_1.out_features == linear_3.out_features
        assert (linear_1.bias is None) == (linear_3.bias is None)
        self.intermediate_size = linear_1.out_features
        self.linear_1 = nn.Linear(
            linear_1.in_features,
            linear_1.out_features + linear_3.out_features,
            bias=linear_1.bias is not None,
            device=linear_1.weight.device,
            dtype=linear_1.weight.dtype,
        )
        with torch.no_grad():
            self.linear_1.weight.copy_(torch.cat((linear_1.weight, linear_3.weight), dim=0))
            if self.linear_1.bias is not None:
                self.linear_1.bias.copy_(torch.cat((linear_1.bias, linear_3.bias), dim=0))
        self.linear_2 = linear_2
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1, h2 = self.linear_1(x).split(self.intermediate_size, dim=-1)
        return self.linear_2(self.activation(h1, h2))


class ConcatLinear(nn.Module):
    def __init__(
        self,
        in_features_list: list[int],
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        assert len(in_features_list) > 1, "ConcatLinear requires at least 2 input features"
        self.in_features_list = in_features_list
        self.in_features = sum(in_features_list)
        self.out_features = out_features
        num_linears = len(in_features_list)
        self.linears = nn.ModuleList(
            [
                nn.Linear(
                    in_features,
                    out_features,
                    bias if idx == num_linears - 1 else False,
                    device,
                    dtype,
                )
                for idx, in_features in enumerate(in_features_list)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # slice x based on in_features_list
        x_splits: list[torch.Tensor] = x.split(self.in_features_list, dim=-1)
        # apply each linear to each slice (we have to make contiguous input for quantization)
        out_splits = [linear(x_split.contiguous()) for linear, x_split in zip(self.linears, x_splits, strict=True)]
        # Sum the results, starting from the first rather than from the integer 0. A bare `sum()`
        # would evaluate `0 + out_splits[0]`, which costs a kernel launch and an allocation on every
        # forward and shows up in a traced graph as an add with a single operand — meaningless to
        # anyone reading the graph, and indistinguishable there from arithmetic that means something.
        return sum(out_splits[1:], start=out_splits[0])

    @staticmethod
    def from_linear(linear: nn.Linear, splits: list[int]) -> "ConcatLinear":
        splits.append(linear.in_features - sum(splits))
        splits = [s for s in splits if s > 0]
        assert len(splits) > 1, "ConcatLinear requires at least 2 input features"
        concat_linear = ConcatLinear(
            in_features_list=splits,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        used_in_features = 0
        for sub_linear in concat_linear.linears:
            assert isinstance(sub_linear, nn.Linear)
            in_features = sub_linear.in_features
            sub_linear.weight.data.copy_(linear.weight[:, used_in_features : used_in_features + in_features])
            used_in_features += in_features
        if linear.bias is not None:
            assert sub_linear.bias is not None
            sub_linear.bias.data.copy_(linear.bias)
        return concat_linear


class SplitOutputLinear(nn.Module):
    """Replaces a fused Linear by splitting its output dimension into separate Linears.

    Each sub-linear shares the same input but projects to a portion of the original output.
    forward() concatenates the outputs to produce the same result as the original fused linear.
    This allows independent quantization of each output partition.
    """

    def __init__(
        self,
        in_features: int,
        out_features_list: list[int],
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        assert len(out_features_list) > 1
        self.out_features_list = out_features_list
        self.in_features = in_features
        self.out_features = sum(out_features_list)
        self.linears = nn.ModuleList(
            [nn.Linear(in_features, out_f, bias=False, device=device, dtype=dtype) for out_f in out_features_list]
        )
        self.bias = nn.Parameter(torch.zeros(self.out_features, device=device, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [linear(x) for linear in self.linears]
        out = torch.cat(parts, dim=-1)
        if self.bias is not None:
            out = out + self.bias
        return out

    @staticmethod
    def from_linear(linear: nn.Linear, splits: list[int]) -> "SplitOutputLinear":
        remaining = linear.out_features - sum(splits)
        if remaining > 0:
            splits = list(splits) + [remaining]
        splits = [s for s in splits if s > 0]
        assert len(splits) > 1, "SplitOutputLinear requires at least 2 output splits"
        sol = SplitOutputLinear(
            in_features=linear.in_features,
            out_features_list=splits,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        used = 0
        for sub_linear in sol.linears:
            out_f = sub_linear.out_features
            sub_linear.weight.data.copy_(linear.weight[used : used + out_f, :])
            used += out_f
        if linear.bias is not None:
            sol.bias.data.copy_(linear.bias)
        return sol


class ShiftedLinear(nn.Module):
    shift: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        shift: float | torch.Tensor,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias, device, dtype)
        self.linear.shifted = True
        device, dtype = self.linear.weight.device, self.linear.weight.dtype
        if not isinstance(shift, torch.Tensor):
            shift = torch.tensor(shift, device=device, dtype=dtype)
        shift = shift.flatten().to(device=device, dtype=dtype)
        shift_features = shift.numel()
        if shift_features > 1:
            assert in_features >= shift_features and in_features % shift_features == 0
            shift = shift.view(-1, 1).expand(-1, in_features // shift_features).flatten()
        self.register_buffer("shift", shift)

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.linear(input + self.shift.view([1] * (input.dim() - 1) + [-1]))

    @staticmethod
    def from_linear(linear: nn.Linear, shift: float | torch.Tensor) -> "ShiftedLinear":
        device, dtype = linear.weight.device, linear.weight.dtype
        shifted = ShiftedLinear(
            in_features=linear.in_features,
            out_features=linear.out_features,
            shift=shift,
            bias=True,
            device=device,
            dtype=dtype,
        )
        shifted.linear.weight.data.copy_(linear.weight)
        shift = shifted.shift
        if shift.numel() == 1:
            shifted_bias = linear.weight.double().sum(dim=1) * shift.double()
        else:
            shifted_bias = torch.matmul(linear.weight.double(), shift.view(1, -1).double())
        shifted_bias = shifted_bias.view(shifted.linear.bias.size())
        if linear.bias is not None:
            shifted.linear.bias.data.copy_((linear.bias.data.double() - shifted_bias).to(dtype))
        else:
            shifted.linear.bias.data.copy_(shifted_bias.to(dtype).neg_())
        return shifted
