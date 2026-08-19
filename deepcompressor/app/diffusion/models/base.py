# -*- coding: utf-8 -*-
"""Model plugin contract and lazy registry for diffusion PTQ."""

import abc
import enum
import fnmatch
import importlib
import importlib.util
import os
import typing as tp
from dataclasses import dataclass, field

import torch
import torch.nn as nn

__all__ = [
    "ActivationCacheLayout",
    "AttentionStructLayout",
    "BlockReplayLayout",
    "CachedActivation",
    "CachedArgument",
    "DenoiserCallLayout",
    "DiffusionModelPlugin",
    "ModelPluginRegistry",
    "DiTModelStructLayout",
    "ExtraModuleLayout",
    "FeedForwardStructLayout",
    "TransformerBlockStructLayout",
    "import_plugin",
    "model_plugin_registry",
]


@dataclass(frozen=True)
class AttentionStructLayout:
    """Model-declared description of the projections inside one attention module.

    ``o_proj`` may be left unset when the output projection lives outside the attention
    module itself; the owning plugin is then responsible for filling it in.

    ``with_rope`` is answered by the plugin rather than probed: whether the rotary embedding
    sits between the projections and the attention is a fact about the model, and nothing in
    the module tree spells it out.
    """

    q_proj: nn.Linear
    q_proj_rname: str
    k_proj: nn.Linear | None = None
    k_proj_rname: str = ""
    v_proj: nn.Linear | None = None
    v_proj_rname: str = ""
    o_proj: nn.Linear | None = None
    o_proj_rname: str = ""
    add_q_proj: nn.Linear | None = None
    add_q_proj_rname: str = ""
    add_k_proj: nn.Linear | None = None
    add_k_proj_rname: str = ""
    add_v_proj: nn.Linear | None = None
    add_v_proj_rname: str = ""
    add_o_proj: nn.Linear | None = None
    add_o_proj_rname: str = ""
    fused_qkv_proj: nn.Linear | None = None
    fused_qkv_proj_rname: str = ""
    fused_add_qkv_proj: nn.Linear | None = None
    fused_add_qkv_proj_rname: str = ""
    with_rope: bool = False
    linear_attn: bool = False
    #: How many query heads the projection is split into, and how wide each one is. Left unset, both
    #: are read off the module as ``module.heads``, which is a diffusers convention and not a thing
    #: every model provides: SeedVR2's ``NaSwinAttention`` stores ``head_dim`` and no head count at
    #: all. A model whose attention does not follow the convention says so here rather than being
    #: unable to say it.
    num_query_heads: int | None = None
    head_size: int | None = None
    #: Whether q and k are normalised before the attention. Defaults to ``module.norm_q is not None``.
    with_qk_norm: bool | None = None
    struct_cls: type | None = None
    extra_fields: tp.Mapping[str, tp.Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtraModuleLayout:
    """A weight outside the blocks that the fixed slots below have no room for.

    There is one input-embed slot and one output-embed slot, which is enough for a model with one
    thing coming in and one going out. A multimodal model has more: MiniMax-H3 projects video *and*
    audio, so two of its Linears had nowhere to be named and were quantized by nobody -- not skipped
    deliberately, just invisible.

    ``rkey`` is an existing role key rather than a new one, so an extra inherits whatever the role
    table already decided for its kind: an audio projection given ``input_embed`` lands at bf16
    because ``role:embed`` does, and follows if that ever changes. Extras are declared by the plugin
    and never guessed, so nothing appears in a struct that the model's own description did not put
    there.
    """

    module: nn.Module
    rname: str
    rkey: str
    post: bool = False
    """Whether it runs after the blocks rather than before."""


@dataclass(frozen=True)
class DiTModelStructLayout:
    input_embed: nn.Module
    input_embed_rname: str
    time_embed: nn.Module
    time_embed_rname: str
    text_embed: nn.Module | None
    text_embed_rname: str
    transformer_blocks: nn.ModuleList
    transformer_blocks_rname: str
    norm_out: nn.Module | None
    norm_out_rname: str
    proj_out: nn.Module | None
    proj_out_rname: str
    text_norm: nn.Module | None = None
    text_norm_rname: str = ""
    single_transformer_blocks: nn.ModuleList | None = None
    single_transformer_blocks_rname: str = ""
    extras: tuple[ExtraModuleLayout, ...] = ()


@dataclass(frozen=True)
class FeedForwardStructLayout:
    module: nn.Module
    up_projs: tuple[nn.Linear, ...]
    up_proj_rnames: tuple[str, ...]
    down_proj: nn.Linear
    down_proj_rname: str
    act_type: str


@dataclass(frozen=True)
class CachedActivation:
    """How one activation tensor of a module is cached for calibration.

    Leaving ``channels_dim`` unset defers it to the first tensor the module is given, together
    with the reshape that matches it. That is what a module needs when the same stream reaches
    it as a sequence from one caller and as an image from another.
    """

    channels_dim: int | None = None
    linear_reshape: bool = False


@dataclass(frozen=True)
class ActivationCacheLayout:
    """Model-declared description of the activations to cache around one module.

    A linear layer or a convolution already describes its own cache, so the only modules that
    need an entry here are the ones a calibration pass replays whole - an attention, a block -
    and only the plugin that declares such a module knows which streams it reads and returns.
    """

    inputs: tp.Mapping[str, CachedActivation] | CachedActivation
    outputs: tp.Mapping[str, CachedActivation] | CachedActivation | None = None


@dataclass(frozen=True)
class DenoiserCallLayout:
    """Model-declared description of how one call of a denoiser is recorded as calibration data.

    A calibration sample is a call the denoiser was once made, written down, and later made
    again. Writing it down needs two facts: which argument the call is replayed with by
    position, and which arguments arrive once for a whole batch and so cannot be split into one
    sample each until they are broadcast.
    """

    leading_argument: str = "hidden_states"
    per_batch_arguments: tuple[str, ...] = ()


class CachedArgument(enum.Enum):
    """Where a block argument comes from when the block is replayed from cache."""

    STREAMED = "streamed"
    """The block before it produced the value, so only the first block's is worth saving."""
    CARRIED = "carried"
    """Every block is given the same value, so it is saved once and reused."""
    LIVE = "live"
    """The caller supplies the value at replay time, unchanged."""


@dataclass(frozen=True)
class BlockReplayLayout:
    """Model-declared description of how a block is called back from its cached activations.

    Blocks are calibrated one after another, each replayed from what the one before it
    produced. Three facts about a block make that possible and none of them can be guessed from
    the outside: the order it takes its activations in, where each one comes from, and which of
    them it returns.
    """

    args: tuple[tuple[str, CachedArgument], ...]
    outputs: tuple[str, ...]
    """The arguments the block returns, in the order it returns them.

    A block that returns a bare tensor returns its first streamed argument.
    """
    activation_kwargs: tuple[str, ...] = ()
    """Keyword arguments holding per-sample activations rather than settings shared by a batch.

    They are cached alongside the positional arguments, so replaying a block with the keyword
    arguments of one recorded call would feed it another batch's activations.
    """

    def streamed_argument(self) -> str:
        return next(name for name, source in self.args if source is CachedArgument.STREAMED)

    def argument_index(self, name: str) -> int:
        return next(index for index, (arg, _) in enumerate(self.args) if arg == name)


@dataclass(frozen=True)
class TransformerBlockStructLayout:
    parallel: bool
    norm_type: str
    add_norm_type: str
    pre_attn_norms: tuple[nn.Module | None, ...]
    pre_attn_norm_rnames: tuple[str, ...]
    attns: tuple[nn.Module, ...]
    attn_rnames: tuple[str, ...]
    pre_attn_add_norms: tuple[nn.Module | None, ...]
    pre_attn_add_norm_rnames: tuple[str, ...]
    pre_ffn_norm: nn.Module | None
    pre_ffn_norm_rname: str
    ffn: nn.Module | None
    ffn_rname: str
    pre_add_ffn_norm: nn.Module | None = None
    pre_add_ffn_norm_rname: str = ""
    add_ffn: nn.Module | None = None
    add_ffn_rname: str = ""
    mod: nn.Module | None = None
    mod_rname: str = ""
    add_mod: nn.Module | None = None
    add_mod_rname: str = ""


def pipeline_is_device_mapped(pipeline: tp.Any) -> bool:
    """Whether accelerate has already placed this pipeline's modules.

    Two shapes to recognise. A `DiffusionPipeline` loaded with a device map carries
    `hf_device_map` itself; a modular pipeline carries nothing at the top and leaves the evidence
    on the components, as the accelerate hook that dispatches each module to its card. Either way
    moving the pipeline afterwards is an error rather than a no-op.
    """
    if getattr(pipeline, "hf_device_map", None):
        return True
    components = getattr(pipeline, "components", None)
    if not isinstance(components, dict):
        return False
    for component in components.values():
        if not isinstance(component, nn.Module):
            continue
        if getattr(component, "hf_device_map", None) or hasattr(component, "_hf_hook"):
            return True
        if any(hasattr(m, "_hf_hook") for m in component.modules()):
            return True
    return False


class DiffusionModelPlugin(abc.ABC):
    """Thin model-specific boundary shared by PTQ and calibration collection."""

    names: tp.ClassVar[tuple[str, ...]]
    family: tp.ClassVar[str]
    requires: tp.ClassVar[tuple[str, ...]] = ()
    export_spec: tp.ClassVar[tp.Any | None] = None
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

    def default_task(self, name: str) -> str:
        """The task one of this model's variants is for, when its name is the only clue.

        A family often ships variants that take a control image, a mask or a source image
        rather than only a prompt, and tell you so in nothing but their name.
        """
        return ""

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
        already_placed = pipeline_is_device_mapped(pipeline)
        if already_placed:
            # accelerate already put every module where it goes; .to() on such a pipeline raises.
            print(f"[pipeline] {cfg.name} is device-mapped, leaving it where accelerate put it", flush=True)
        else:
            print(f"[pipeline] moving {cfg.name} to {device}", flush=True)
            pipeline = pipeline.to(device)
            print(f"[pipeline] moved {cfg.name} to {device}", flush=True)
        model = self.extract_model(pipeline)
        if apply_patches and already_placed:
            # The patches swap modules out, and a replacement carries none of the accelerate
            # hooks that move tensors between the cards a mapped model is spread over -- the
            # next module would be handed a tensor from the wrong device. A mapped model is
            # here to be run, not quantized, and what a run records is the denoiser's own
            # inputs, which these patches do not touch.
            print(f"[pipeline] skipping graph patches for {cfg.name}: it is device-mapped", flush=True)
        elif apply_patches:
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

    def split_fused_projections(self, module: nn.Module) -> bool:
        """Split one of this model's fused projections, and report whether anything changed.

        A projection that produces several unrelated results - queries, keys, values and a gate
        in one matrix - has to become several projections before quantization, which measures
        error and fits scales per projection. The replacement computes the same function.
        """
        return False

    @property
    def collect_scope(self) -> str:
        """The name this model's own collection options are parsed under."""
        return type(self).__name__.removesuffix("Plugin").lower()

    def export_specs(self) -> tuple[tp.Any, ...]:
        """Every backend export specification this plugin's models can be serialized by.

        One plugin standing in for several models may have one per model. Declaring them here
        is what makes a model exportable: the converter has no list of its own to be added to.
        """
        return () if self.export_spec is None else (self.export_spec,)

    def collect_options_class(self) -> type | None:
        """Declare the options this model's collector takes beyond the ones every collector has.

        Where a repository was checked out, how long an instruction is padded to, which of a
        model's optional stages to load - a model that draws its own samples needs to be told
        things no other model has an opinion about. Declaring them here keeps them out of the
        shared collection config, and off the command line of every model that has no use
        for them.
        """
        return None

    def build_calib_dataset(self, cfg: tp.Any, options: tp.Any = None) -> tp.Any | None:
        return None

    def collect_calib_samples(
        self,
        config: tp.Any,
        collect_config: tp.Any,
        dataset: tp.Any,
        options: tp.Any = None,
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

    def struct_factory(self, kind: str) -> tp.Callable[..., tp.Any] | None:
        """Return a lazy model-owned struct factory for a construction layer."""
        return None

    def transformer_block_layout(self, module: nn.Module) -> TransformerBlockStructLayout | None:
        return None

    def dit_model_layout(self, module: nn.Module) -> DiTModelStructLayout | None:
        return None

    def feed_forward_layout(self, module: nn.Module) -> FeedForwardStructLayout | None:
        from .layouts import default_feed_forward_layout

        return default_feed_forward_layout(module)

    def attention_layout(self, module: nn.Module, *, parent: tp.Any = None) -> AttentionStructLayout | None:
        from .layouts import default_attention_layout

        return default_attention_layout(module, parent=parent)

    def activation_cache_layout(self, module: nn.Module) -> ActivationCacheLayout | None:
        from .layouts import default_activation_cache_layout

        return default_activation_cache_layout(module)

    def block_replay_layout(self, module: nn.Module) -> BlockReplayLayout:
        from .layouts import default_block_replay_layout

        return default_block_replay_layout(module)

    def denoiser_call_layout(self, module: nn.Module) -> DenoiserCallLayout | None:
        from .layouts import default_denoiser_call_layout

        return default_denoiser_call_layout(module)

    def trim_calib_sample(self, module: nn.Module, sample: dict[str, tp.Any]) -> None:
        """Drop in place what one saved sample can reconstruct when it is loaded again."""

    def struct_classes(self) -> tuple[type, ...]:
        """Model struct classes this plugin contributes to the global quantization key map."""
        return ()

    def model_types(self) -> tuple[type[nn.Module], ...]:
        return ()

    def pipeline_types(self) -> tuple[type, ...]:
        return ()

    def block_types(self) -> tuple[type[nn.Module], ...]:
        return ()

    def attention_types(self) -> tuple[type[nn.Module], ...]:
        return ()

    def feed_forward_types(self) -> tuple[type[nn.Module], ...]:
        return ()


class ModelPluginRegistry:
    """Ordered registry with exact duplicate protection and lazy builtin loading."""

    def __init__(self) -> None:
        self._plugins: list[DiffusionModelPlugin] = []
        self._builtins_loaded = False
        self._factories_bound = False
        self._owned_types: tuple[tuple[DiffusionModelPlugin, tuple[type, ...]], ...] | None = None

    def bind_struct_factories(self) -> None:
        """Populate the struct construction tables from every plugin's declared module types.

        Deferred until a struct is actually built: resolving the types imports optional model
        repositories, which must not happen just because a plugin was selected by name.
        """
        if self._factories_bound:
            return
        self._factories_bound = True
        for plugin in self.plugins:
            self._bind_one(plugin)

    @staticmethod
    def _bind_one(plugin: "DiffusionModelPlugin") -> None:
        from ..nn.struct import register_plugin_struct_factories

        register_plugin_struct_factories(plugin)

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
        self._owned_types = None
        if self._factories_bound:
            self._bind_one(instance)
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
            ".boogu",
            ".minimax_h3",
            ".zimage",
            ".sd_unet",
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

    @staticmethod
    def _declared_types(plugin: "DiffusionModelPlugin", method: str) -> tuple[type, ...]:
        """Resolve the types a plugin declares, skipping the ones its repository cannot supply.

        Naming a type imports the repository that defines it, which a plugin for a model this
        installation does not have cannot do. It answers for no module then, rather than
        stopping the search for the plugin that does.
        """
        try:
            return tuple(getattr(plugin, method)())
        except ImportError:
            return ()

    def _find(self, obj: tp.Any, method: str) -> DiffusionModelPlugin | None:
        self.load_builtins()
        return next(
            (plugin for plugin in self._plugins if isinstance(obj, self._declared_types(plugin, method))),
            None,
        )

    def find_model(self, model: nn.Module) -> DiffusionModelPlugin | None:
        return self._find(model, "model_types")

    def find_pipeline(self, pipeline: tp.Any) -> DiffusionModelPlugin | None:
        return self._find(pipeline, "pipeline_types")

    def find_block(self, block: nn.Module) -> DiffusionModelPlugin | None:
        return self._find(block, "block_types")

    def denoiser_call_layout(self, module: nn.Module) -> DenoiserCallLayout:
        """Return how one call of this denoiser is recorded as a calibration sample."""
        plugin = self.find_model(module)
        layout = plugin.denoiser_call_layout(module) if plugin is not None else None
        if layout is not None:
            return layout
        from .layouts import default_denoiser_call_layout

        return default_denoiser_call_layout(module)

    def trim_calib_sample(self, module: nn.Module, sample: dict[str, tp.Any]) -> None:
        """Let the model drop what one saved sample repeats."""
        plugin = self.find_model(module)
        if plugin is not None:
            plugin.trim_calib_sample(module, sample)

    def activation_cache_layout(self, module: nn.Module) -> ActivationCacheLayout | None:
        """Return how to cache the activations of a module, or `None` if it describes its own."""
        plugin = self.find_owner(module)
        if plugin is not None:
            return plugin.activation_cache_layout(module)
        from .layouts import default_activation_cache_layout

        return default_activation_cache_layout(module)

    def block_replay_layout(self, module: nn.Module) -> BlockReplayLayout | None:
        """Return how to replay a transformer block, or `None` if the module is not one."""
        plugin = self.find_block(module)
        return plugin.block_replay_layout(module) if plugin is not None else None

    def find_owner(self, module: nn.Module) -> DiffusionModelPlugin | None:
        """Return the plugin that declares this module's type, out of blocks, attentions and FFNs.

        Plugins that share a model's modules answer for the same types, so the earliest
        registration wins and every module is handled once.
        """
        return next((plugin for plugin, types in self._owners() if isinstance(module, types)), None)

    def _owners(self) -> tuple[tuple[DiffusionModelPlugin, tuple[type, ...]], ...]:
        if self._owned_types is None:
            owners = []
            for plugin in self.plugins:
                types: list[type] = []
                for method in ("block_types", "attention_types", "feed_forward_types"):
                    types.extend(self._declared_types(plugin, method))
                if types:
                    owners.append((plugin, tuple(dict.fromkeys(types))))
            self._owned_types = tuple(owners)
        return self._owned_types

    @property
    def plugins(self) -> tuple[DiffusionModelPlugin, ...]:
        self.load_builtins()
        return tuple(self._plugins)

    def default_task(self, name: str) -> str:
        """Ask the model that owns this name which task its variant is for, if it says.

        Deliberately does not check the plugin's requirements: naming a model must not need
        its repository installed.
        """
        for plugin in self.plugins:
            if plugin.matches_name(name):
                task = plugin.default_task(name)
                if task:
                    return task
        return ""

    def export_specs(self) -> tuple[tp.Any, ...]:
        """Every export specification any model has declared, in no particular order.

        Which one a checkpoint belongs to is decided by how specifically each spec claims its
        name, so this deliberately does not promise an order for that to be read out of.
        """
        return tuple(spec for plugin in self.plugins for spec in plugin.export_specs())

    def collect_options_classes(self) -> tuple[tuple[str, type], ...]:
        """Every model-declared set of collection options, with the scope it is parsed under."""
        declared: dict[str, type] = {}
        for plugin in self.plugins:
            options_class = plugin.collect_options_class()
            if options_class is None:
                continue
            scope = plugin.collect_scope
            registered = declared.setdefault(scope, options_class)
            if registered is not options_class:
                raise ValueError(f"Two model plugins declare collection options under scope {scope!r}")
        return tuple(declared.items())

    def model_types(self) -> tuple[type[nn.Module], ...]:
        return self._collect_types("model_types")

    def pipeline_types(self) -> tuple[type, ...]:
        return self._collect_types("pipeline_types")

    def block_types(self) -> tuple[type[nn.Module], ...]:
        return self._collect_types("block_types")

    def _collect_types(self, method: str) -> tuple[type, ...]:
        collected = []
        for plugin in self.plugins:
            collected.extend(self._declared_types(plugin, method))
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
