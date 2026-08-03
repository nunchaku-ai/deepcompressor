# -*- coding: utf-8 -*-
"""Runtime tensor-DAG probe based on TorchFunctionMode and module scopes."""

import argparse
import contextlib
import dataclasses
import os
import typing as tp
import weakref
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

from .spec import GraphModuleCall, GraphOperatorCall, GraphTensor, GraphTrace

__all__ = ["GraphProbe", "probe_module"]


def _iter_tensors(value: tp.Any) -> tp.Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _iter_tensors(getattr(value, field.name))


def _join_path(parent: str, child: str) -> str:
    return f"{parent}.{child}" if parent else child


def _discover_owned_modules(root: nn.Module) -> dict[nn.Module, str]:
    """Find registered modules plus modules hanging from plain processor objects."""
    discovered: dict[nn.Module, str] = {}
    visited: set[int] = set()

    def visit(value: tp.Any, path: str, depth: int) -> None:
        if depth > 12 or id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, nn.Module):
            discovered.setdefault(value, path)
            for name, child in value._modules.items():
                if child is not None:
                    visit(child, _join_path(path, name), depth + 1)
            for name, child in vars(value).items():
                if name.startswith("_") or isinstance(child, (torch.Tensor, nn.Parameter, nn.Module)):
                    continue
                visit(child, _join_path(path, name), depth + 1)
            return
        if isinstance(value, dict):
            for name, child in value.items():
                visit(child, _join_path(path, str(name)), depth + 1)
            return
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, _join_path(path, str(index)), depth + 1)
            return
        value_type = type(value)
        if value_type.__module__ == "builtins" or value_type.__module__.startswith(("torch.", "numpy")):
            return
        try:
            attributes = vars(value)
        except TypeError:
            return
        for name, child in attributes.items():
            if not name.startswith("_"):
                visit(child, _join_path(path, name), depth + 1)

    visit(root, "", 0)
    return discovered


class _ProbeFunctionMode(TorchFunctionMode):
    def __init__(self, probe: "GraphProbe") -> None:
        super().__init__()
        self.probe = probe

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        input_ids = tuple(self.probe._tensor_id(tensor) for tensor in _iter_tensors((args, kwargs)))
        output = func(*args, **kwargs)
        output_ids = tuple(self.probe._tensor_id(tensor) for tensor in _iter_tensors(output))
        op_name = f"{getattr(func, '__module__', '')}.{getattr(func, '__name__', str(func))}".lstrip(".")
        metadata = self.probe._operator_metadata(op_name, args, kwargs)
        call_id = f"op:{len(self.probe._operators)}"
        self.probe._operators.append(
            GraphOperatorCall(
                id=call_id,
                op=op_name,
                scope=self.probe._scope[-1] if self.probe._scope else "",
                inputs=input_ids,
                outputs=output_ids,
                metadata=metadata,
            )
        )
        for tensor_id in output_ids:
            self.probe._producers[tensor_id] = call_id
        for tensor_id in input_ids:
            self.probe._consumers[tensor_id].append(call_id)
        return output


class GraphProbe:
    """Capture one real forward pass as a serializable tensor-level DAG."""

    def __init__(self, model: nn.Module, *, probe_config: dict[str, tp.Any] | None = None) -> None:
        self.model = model
        self.probe_config = probe_config or {}
        self._owners = _discover_owned_modules(model)
        self._tensor_ids: dict[int, tuple[weakref.ReferenceType[torch.Tensor], str]] = {}
        self._tensor_meta: dict[str, tuple[tuple[int, ...], str, str]] = {}
        self._producers: dict[str, str] = {}
        self._consumers: dict[str, list[str]] = defaultdict(list)
        self._operators: list[GraphOperatorCall] = []
        self._modules: list[GraphModuleCall] = []
        self._scope: list[str] = []
        self._module_frames: dict[nn.Module, list[tuple[tuple[str, ...], int]]] = {}
        self._module_call_counts: Counter[str] = Counter()

    def _tensor_id(self, tensor: torch.Tensor) -> str:
        object_id = id(tensor)
        known = self._tensor_ids.get(object_id)
        if known is not None and known[0]() is tensor:
            return known[1]

        tensor_id = f"tensor:{len(self._tensor_meta)}"
        self._tensor_ids[object_id] = (weakref.ref(tensor), tensor_id)
        if tensor_id not in self._tensor_meta:
            self._tensor_meta[tensor_id] = (tuple(tensor.shape), str(tensor.dtype), str(tensor.device))
        return tensor_id

    @staticmethod
    def _operator_metadata(op_name: str, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any]) -> dict[str, tp.Any]:
        name = op_name.lower()
        metadata: dict[str, tp.Any] = {}
        if "cat" in name:
            metadata["dim"] = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            metadata["widths"] = [tensor.shape[metadata["dim"]] for tensor in _iter_tensors(args[0])]
        elif any(token in name for token in ("split", "chunk")):
            sections = kwargs.get(
                "split_size_or_sections", kwargs.get("chunks", args[1] if len(args) > 1 else None)
            )
            metadata["sections"] = list(sections) if isinstance(sections, (list, tuple)) else sections
            metadata["dim"] = kwargs.get("dim", args[2] if len(args) > 2 else 0)
        return metadata

    def _pre_hook(self, path: str, module: nn.Module, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any]) -> None:
        input_ids = tuple(self._tensor_id(tensor) for tensor in _iter_tensors((args, kwargs)))
        call_index = self._module_call_counts[path]
        self._module_call_counts[path] += 1
        self._module_frames.setdefault(module, []).append((input_ids, call_index))
        self._scope.append(path)

    def _post_hook(
        self,
        path: str,
        module: nn.Module,
        args: tuple[tp.Any, ...],
        kwargs: dict[str, tp.Any],
        output: tp.Any,
    ) -> None:
        input_ids, call_index = self._module_frames[module].pop()
        output_ids = tuple(self._tensor_id(tensor) for tensor in _iter_tensors(output))
        call_id = f"module:{len(self._modules)}"
        self._modules.append(
            GraphModuleCall(
                id=call_id,
                path=path,
                module_type=f"{type(module).__module__}.{type(module).__qualname__}",
                inputs=input_ids,
                outputs=output_ids,
                call_index=call_index,
            )
        )
        for tensor_id in input_ids:
            self._consumers[tensor_id].append(call_id)
        if self._scope:
            self._scope.pop()

    def run(self, *args: tp.Any, **kwargs: tp.Any) -> tuple[GraphTrace, tp.Any]:
        handles = []
        for module, path in self._owners.items():
            handles.append(
                module.register_forward_pre_hook(
                    lambda module, args, kwargs, path=path: self._pre_hook(path, module, args, kwargs),
                    with_kwargs=True,
                )
            )
            handles.append(
                module.register_forward_hook(
                    lambda module, args, kwargs, output, path=path: self._post_hook(
                        path, module, args, kwargs, output
                    ),
                    with_kwargs=True,
                    always_call=True,
                )
            )
        try:
            inference_context = (
                torch.inference_mode()
                if self.probe_config.get("inference_mode", True)
                else contextlib.nullcontext()
            )
            with inference_context, _ProbeFunctionMode(self):
                output = self.model(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
            self._scope.clear()
        tensors = tuple(
            GraphTensor(
                id=tensor_id,
                shape=metadata[0],
                dtype=metadata[1],
                device=metadata[2],
                producer=self._producers.get(tensor_id),
                consumers=tuple(self._consumers.get(tensor_id, [])),
            )
            for tensor_id, metadata in self._tensor_meta.items()
        )
        trace = GraphTrace(
            model_type=f"{type(self.model).__module__}.{type(self.model).__qualname__}",
            tensors=tensors,
            operators=tuple(self._operators),
            modules=tuple(self._modules),
            probe=self.probe_config,
        )
        return trace, output


def probe_module(
    model: nn.Module,
    *args: tp.Any,
    probe_config: dict[str, tp.Any] | None = None,
    **kwargs: tp.Any,
) -> GraphTrace:
    trace, _ = GraphProbe(model, probe_config=probe_config).run(*args, **kwargs)
    return trace


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe a diffusion transformer graph and generate a transform spec")
    parser.add_argument("configs", nargs="+", help="Diffusion model and quantization YAML files")
    parser.add_argument("--sample", help="Calibration .pt sample; defaults to the first configured sample")
    parser.add_argument("--output", help="Output graph YAML path")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    from deepcompressor.app.diffusion.config import DiffusionPtqRunConfig
    from deepcompressor.app.diffusion.models import model_plugin_registry

    config, _ = DiffusionPtqRunConfig.get_parser().parse_args(args.configs)
    sample_path = args.sample
    if sample_path is None:
        sample_path = config.quant.calib.get_sample_path()
    if not os.path.isfile(sample_path):
        raise FileNotFoundError(f"Calibration sample not found: {sample_path}")
    sample = torch.load(sample_path, map_location=args.device, weights_only=False)
    pipeline = config.pipeline.build(device=args.device, apply_patches=False)
    plugin = model_plugin_registry.maybe_get(config.pipeline.name)
    model = plugin.extract_model(pipeline) if plugin is not None else (
        pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer
    )
    input_args = sample.get("input_args", ())
    input_kwargs = sample.get("input_kwargs", {})
    trace = probe_module(
        model,
        *input_args,
        probe_config={"sample": os.path.normpath(sample_path), "device": args.device},
        **input_kwargs,
    )
    from .patterns import discover_graph_transforms

    spec = discover_graph_transforms(trace, model)
    output = args.output or os.path.join("configs", "graph", f"{config.pipeline.name}.graph.yaml")
    spec.dump(output)
    print(
        f"wrote {output}: fingerprint={trace.fingerprint} "
        f"transforms={len(spec.transforms)} skipped={len(spec.skipped)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
