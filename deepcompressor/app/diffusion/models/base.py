# -*- coding: utf-8 -*-
"""Model plugin contract and lazy registry for diffusion PTQ."""

import abc
import fnmatch
import importlib
import importlib.util
import os
import typing as tp

import torch
import torch.nn as nn

__all__ = [
    "DiffusionModelPlugin",
    "ModelPluginRegistry",
    "import_plugin",
    "model_plugin_registry",
]


class DiffusionModelPlugin(abc.ABC):
    """Thin model-specific boundary shared by PTQ and calibration collection."""

    names: tp.ClassVar[tuple[str, ...]]
    family: tp.ClassVar[str]
    requires: tp.ClassVar[tuple[str, ...]] = ()
    export_spec: tp.ClassVar[tp.Any | None] = None
    struct_kind: tp.ClassVar[str] = "dit"
    automatic_graph_transforms: tp.ClassVar[bool] = False

    def matches_name(self, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in self.names)

    def check_requirements(self) -> None:
        missing = [requirement for requirement in self.requires if importlib.util.find_spec(requirement) is None]
        if missing:
            names = ", ".join(missing)
            raise ImportError(f"Plugin {type(self).__name__} requires unavailable modules: {names}")

    def build_device(self, cfg: tp.Any) -> str | torch.device:
        return cfg.device

    @abc.abstractmethod
    def build_pipeline(
        self,
        cfg: tp.Any,
        *,
        dtype: torch.dtype,
        device: str | torch.device,
        apply_patches: bool = True,
    ) -> tp.Any:
        """Build a pipeline or a bare denoising module."""

    def extract_model(self, pipeline: tp.Any) -> nn.Module:
        if isinstance(pipeline, nn.Module):
            return pipeline
        model = pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer
        if not isinstance(model, nn.Module):
            raise TypeError(f"Plugin {type(self).__name__} did not produce an nn.Module denoiser")
        return model

    def finalize_pipeline(
        self,
        pipeline: tp.Any,
        cfg: tp.Any,
        *,
        device: str | torch.device,
        apply_patches: bool,
    ) -> tp.Any:
        print(f"[pipeline] moving {cfg.name} to {device}", flush=True)
        pipeline = pipeline.to(device)
        print(f"[pipeline] moved {cfg.name} to {device}", flush=True)
        model = self.extract_model(pipeline)
        if apply_patches:
            from ..nn.patch import (
                replace_fused_linear_with_concat_linear,
                replace_up_block_conv_with_concat_conv,
                shift_input_activations,
            )

            print(f"[pipeline] patch fused linear for {cfg.name}", flush=True)
            replace_fused_linear_with_concat_linear(model)
            print(f"[pipeline] patch up block conv for {cfg.name}", flush=True)
            replace_up_block_conv_with_concat_conv(model)
            if cfg.shift_activations:
                print(f"[pipeline] shift activations for {cfg.name}", flush=True)
                shift_input_activations(model)
        self.post_build(model, cfg)
        print(f"[pipeline] build complete for {cfg.name}", flush=True)
        return pipeline

    def extract_text_encoders(
        self,
        pipeline: tp.Any,
        supported: tuple[type, ...],
    ) -> list[tuple[str, tp.Any, tp.Any]]:
        results = []
        for key in vars(pipeline):
            if not key.startswith("text_encoder"):
                continue
            suffix = key[len("text_encoder") :]
            encoder = getattr(pipeline, key)
            tokenizer = getattr(pipeline, f"tokenizer{suffix}")
            if not supported or isinstance(encoder, supported):
                results.append((key, encoder, tokenizer))
        return results

    def post_build(self, model: nn.Module, cfg: tp.Any) -> None:
        """Apply model-level changes shared by PTQ and calibration collection."""

    def build_calib_dataset(self, cfg: tp.Any) -> tp.Any | None:
        return None

    def collect_calib_samples(
        self,
        config: tp.Any,
        collect_config: tp.Any,
        dataset: tp.Any,
    ) -> bool:
        return False

    def prepare_calib_inputs(self, model: nn.Module, batch: tp.Any) -> tp.Any:
        return batch

    def graph_transform_overrides(self) -> tp.Any | None:
        return None

    def automatic_graph_spec_path(self, cfg: tp.Any) -> str:
        if not self.automatic_graph_transforms:
            return ""
        return os.path.join("configs", "graph", f"{cfg.name}.graph.yaml")

    def cache_identity(self, cfg: tp.Any) -> str:
        return ""

    def struct_overrides(self) -> tp.Any | None:
        return None

    def default_layer_overrides(self) -> tuple[tp.Any, ...]:
        return ()

    def model_types(self) -> tuple[type[nn.Module], ...]:
        return ()

    def pipeline_types(self) -> tuple[type, ...]:
        return ()

    def block_types(self) -> tuple[type[nn.Module], ...]:
        return ()


class ModelPluginRegistry:
    """Ordered registry with exact duplicate protection and lazy builtin loading."""

    def __init__(self) -> None:
        self._plugins: list[DiffusionModelPlugin] = []
        self._builtins_loaded = False

    def register(
        self,
        plugin: DiffusionModelPlugin | type[DiffusionModelPlugin],
        *,
        overwrite: bool = False,
    ) -> DiffusionModelPlugin:
        instance = plugin() if isinstance(plugin, type) else plugin
        for name in instance.names:
            duplicates = [registered for registered in self._plugins if name in registered.names]
            if duplicates and not overwrite:
                raise ValueError(f"Model plugin pattern already registered: {name}")
            if overwrite:
                self._plugins = [registered for registered in self._plugins if name not in registered.names]
        self._plugins.append(instance)
        return instance

    def load_builtins(self) -> None:
        if self._builtins_loaded:
            return
        self._builtins_loaded = True
        for module in (
            ".generic",
            ".flux",
            ".qwenimage",
            ".flux2_klein",
            ".sgfr",
            ".boogu",
            ".zimage",
        ):
            importlib.import_module(module, __package__)

    def get(self, name: str) -> DiffusionModelPlugin:
        self.load_builtins()
        matches = [plugin for plugin in self._plugins if plugin.matches_name(name)]
        if not matches:
            raise KeyError(f"No diffusion model plugin registered for {name}")
        if len(matches) > 1:
            plugins = ", ".join(type(plugin).__name__ for plugin in matches)
            raise RuntimeError(f"Ambiguous diffusion model plugins for {name}: {plugins}")
        matches[0].check_requirements()
        return matches[0]

    def maybe_get(self, name: str) -> DiffusionModelPlugin | None:
        try:
            return self.get(name)
        except KeyError:
            return None

    def find_model(self, model: nn.Module) -> DiffusionModelPlugin | None:
        self.load_builtins()
        return next((plugin for plugin in self._plugins if isinstance(model, plugin.model_types())), None)

    def find_pipeline(self, pipeline: tp.Any) -> DiffusionModelPlugin | None:
        self.load_builtins()
        return next((plugin for plugin in self._plugins if isinstance(pipeline, plugin.pipeline_types())), None)

    @property
    def plugins(self) -> tuple[DiffusionModelPlugin, ...]:
        self.load_builtins()
        return tuple(self._plugins)

    def model_types(self) -> tuple[type[nn.Module], ...]:
        return self._collect_types("model_types")

    def pipeline_types(self) -> tuple[type, ...]:
        return self._collect_types("pipeline_types")

    def block_types(self) -> tuple[type[nn.Module], ...]:
        return self._collect_types("block_types")

    def _collect_types(self, method: str) -> tuple[type, ...]:
        collected = []
        for plugin in self.plugins:
            try:
                collected.extend(getattr(plugin, method)())
            except ImportError:
                continue
        return tuple(dict.fromkeys(collected))


model_plugin_registry = ModelPluginRegistry()


def import_plugin(module: str) -> DiffusionModelPlugin | tuple[DiffusionModelPlugin, ...]:
    """Import a plugin module and return the newly registered plugin instances."""
    before = set(id(plugin) for plugin in model_plugin_registry.plugins)
    importlib.import_module(module)
    added = tuple(plugin for plugin in model_plugin_registry.plugins if id(plugin) not in before)
    if not added:
        raise RuntimeError(f"Module {module} did not register a diffusion model plugin")
    return added[0] if len(added) == 1 else added
