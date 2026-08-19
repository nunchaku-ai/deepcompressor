# -*- coding: utf-8 -*-
"""Flux.1 diffusion model plugin."""

import dataclasses
import os
from pathlib import Path

from deepcompressor.backend.nunchaku.specs import FLUX1_EXPORT_SPEC

from .base import (
    ActivationCacheLayout,
    CachedActivation,
    DiTModelStructLayout,
    DiffusionModelPlugin,
    FeedForwardStructLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)


def single_stream_block_cache_layout(modulation_kwarg: str) -> ActivationCacheLayout:
    """Describe the activations of a block that folds both streams through one attention.

    Such a block is replayed whole to measure what its query and key projections cost, so its
    modulation has to be cached alongside the two streams it mixes.
    """
    sequence = CachedActivation(channels_dim=-1, linear_reshape=True)
    return ActivationCacheLayout(
        inputs={
            "hidden_states": sequence,
            "encoder_hidden_states": sequence,
            modulation_kwarg: CachedActivation(channels_dim=1, linear_reshape=True),
        },
        outputs={"encoder_hidden_states": sequence, "hidden_states": sequence},
    )


JOINT_ATTENTION_CACHE_LAYOUT = ActivationCacheLayout(
    inputs={"hidden_states": CachedActivation(), "encoder_hidden_states": CachedActivation()},
    outputs=CachedActivation(),
)
"""A joint attention reads one stream per input; the shape they arrive in decides their layout."""


def _hf_cache_roots() -> list[Path]:
    roots = []
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        roots.append(Path(os.environ["HUGGINGFACE_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.extend(
        [Path("/hpfs/huggingface_cache"), Path.home() / ".cache" / "huggingface" / "hub"]
    )
    return list(dict.fromkeys(root.expanduser() for root in roots))


def resolve_local_hf_snapshot(model_id: str) -> Path | None:
    model_cache_name = f"models--{model_id.replace('/', '--')}"
    for root in _hf_cache_roots():
        model_root = root / model_cache_name
        refs_main = model_root / "refs" / "main"
        if refs_main.exists():
            snapshot = model_root / "snapshots" / refs_main.read_text(encoding="utf-8").strip()
            if snapshot.exists():
                return snapshot
        snapshots_dir = model_root / "snapshots"
        if snapshots_dir.exists():
            snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
            if snapshots:
                return snapshots[-1]
    return None


class FluxPlugin(DiffusionModelPlugin):
    names = ("flux.1-*",)
    family = "flux"
    export_spec = FLUX1_EXPORT_SPEC

    _paths = {
        "flux.1-dev": "black-forest-labs/FLUX.1-dev",
        "flux.1-canny-dev": "black-forest-labs/FLUX.1-Canny-dev",
        "flux.1-depth-dev": "black-forest-labs/FLUX.1-Depth-dev",
        "flux.1-fill-dev": "black-forest-labs/FLUX.1-Fill-dev",
        "flux.1-kontext-dev": "black-forest-labs/FLUX.1-Kontext-dev",
        "flux.1-schnell": "black-forest-labs/FLUX.1-schnell",
    }

    _tasks = {
        "flux.1-canny-dev": "canny-to-image",
        "flux.1-depth-dev": "depth-to-image",
        "flux.1-fill-dev": "inpainting",
        "flux.1-kontext-dev": "image-to-image",
    }

    def default_task(self, name):
        return self._tasks.get(name, "")

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers import AutoPipelineForText2Image, FluxControlPipeline, FluxFillPipeline

        path = cfg.path or self._paths.get(cfg.name)
        if not path:
            raise ValueError(f"Path for {cfg.name} is not specified.")
        if cfg.name in ("flux.1-canny-dev", "flux.1-depth-dev"):
            pipeline = FluxControlPipeline.from_pretrained(path, torch_dtype=dtype)
        elif cfg.name == "flux.1-fill-dev":
            pipeline = FluxFillPipeline.from_pretrained(path, torch_dtype=dtype)
        elif cfg.name == "flux.1-kontext-dev":
            pipeline = self._build_kontext(dtype)
            apply_patches = False
        else:
            pipeline = AutoPipelineForText2Image.from_pretrained(path, torch_dtype=dtype)
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )

    @staticmethod
    def _build_kontext(dtype):
        from diffusers import FlowMatchEulerDiscreteScheduler, FluxKontextPipeline
        from diffusers.models import AutoencoderKL, FluxTransformer2DModel
        from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

        kontext_snapshot = resolve_local_hf_snapshot("black-forest-labs/FLUX.1-Kontext-dev")
        dev_snapshot = resolve_local_hf_snapshot("black-forest-labs/FLUX.1-dev")
        if kontext_snapshot is None or dev_snapshot is None:
            missing = "Kontext" if kontext_snapshot is None else "FLUX.1-dev"
            raise FileNotFoundError(f"Local cache for {missing} was not found.")
        transformer_ckpt = kontext_snapshot / "flux1-kontext-dev.safetensors"
        vae_ckpt = kontext_snapshot / "ae.safetensors"
        if not transformer_ckpt.exists() or not vae_ckpt.exists():
            raise FileNotFoundError(f"Incomplete Kontext snapshot: {kontext_snapshot}")
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(dev_snapshot), subfolder="scheduler", local_files_only=True
        )
        text_encoder = CLIPTextModel.from_pretrained(
            str(dev_snapshot), subfolder="text_encoder", torch_dtype=dtype, local_files_only=True
        )
        tokenizer = CLIPTokenizer.from_pretrained(
            str(dev_snapshot), subfolder="tokenizer", local_files_only=True
        )
        text_encoder_2 = T5EncoderModel.from_pretrained(
            str(dev_snapshot), subfolder="text_encoder_2", torch_dtype=dtype, local_files_only=True
        )
        tokenizer_2 = T5TokenizerFast.from_pretrained(
            str(dev_snapshot), subfolder="tokenizer_2", local_files_only=True
        )
        vae = AutoencoderKL.from_single_file(
            str(vae_ckpt),
            config=str(dev_snapshot),
            subfolder="vae",
            torch_dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
        transformer = FluxTransformer2DModel.from_single_file(
            str(transformer_ckpt),
            config=str(dev_snapshot),
            subfolder="transformer",
            torch_dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
        return FluxKontextPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
        )

    def model_types(self):
        from diffusers.models import FluxTransformer2DModel

        return (FluxTransformer2DModel,)

    def pipeline_types(self):
        from diffusers import (
            FluxControlPipeline,
            FluxFillPipeline,
            FluxKontextPipeline,
            FluxPipeline,
        )

        return (FluxPipeline, FluxControlPipeline, FluxFillPipeline, FluxKontextPipeline)

    def block_types(self):
        from diffusers.models.transformers.transformer_flux import (
            FluxSingleTransformerBlock,
            FluxTransformerBlock,
        )

        return (FluxTransformerBlock, FluxSingleTransformerBlock)

    def attention_types(self):
        from diffusers.models.transformers.transformer_flux import FluxAttention

        return (FluxAttention,)

    def feed_forward_types(self):
        from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

        return (FluxSingleTransformerBlock,)

    def activation_cache_layout(self, module):
        from diffusers.models.transformers.transformer_flux import (
            FluxAttention,
            FluxSingleTransformerBlock,
        )

        if isinstance(module, FluxSingleTransformerBlock):
            return single_stream_block_cache_layout("temb")
        if isinstance(module, FluxAttention):
            return JOINT_ATTENTION_CACHE_LAYOUT
        return super().activation_cache_layout(module)

    def split_fused_projections(self, module):
        from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

        from deepcompressor.nn.patch.linear import ConcatLinear

        if not isinstance(module, FluxSingleTransformerBlock):
            return False
        # A single-stream block concatenates the attention output with the MLP output and reads
        # both through one projection, so the projection is split along its input.
        proj_out = module.proj_out
        module.proj_out = ConcatLinear.from_linear(proj_out, [proj_out.out_features])
        return True

    def dit_model_layout(self, module):
        from diffusers.models import FluxTransformer2DModel

        if not isinstance(module, FluxTransformer2DModel):
            return None
        return DiTModelStructLayout(
            input_embed=module.x_embedder,
            input_embed_rname="x_embedder",
            time_embed=module.time_text_embed,
            time_embed_rname="time_text_embed",
            text_embed=module.context_embedder,
            text_embed_rname="context_embedder",
            transformer_blocks=module.transformer_blocks,
            transformer_blocks_rname="transformer_blocks",
            single_transformer_blocks=module.single_transformer_blocks,
            single_transformer_blocks_rname="single_transformer_blocks",
            norm_out=module.norm_out,
            norm_out_rname="norm_out",
            proj_out=module.proj_out,
            proj_out_rname="proj_out",
        )

    def attention_layout(self, module, *, parent=None):
        from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

        from deepcompressor.nn.patch.linear import ConcatLinear

        layout = super().attention_layout(module, parent=parent)
        if layout is None:
            return None
        layout = dataclasses.replace(layout, with_rope=True)
        if layout.o_proj is not None:
            return layout
        # The single-stream block folds attention output and MLP output into one projection.
        if parent is None or not isinstance(parent.module, FluxSingleTransformerBlock):
            return layout
        proj_out = parent.module.proj_out
        if not isinstance(proj_out, ConcatLinear) or len(proj_out.linears) != 2:
            raise TypeError("Flux single-stream proj_out must be a two-way ConcatLinear")
        return dataclasses.replace(
            layout, o_proj=proj_out.linears[0], o_proj_rname=".proj_out.linears.0"
        )

    def transformer_block_layout(self, module):
        from diffusers.models.transformers.transformer_flux import (
            FluxSingleTransformerBlock,
            FluxTransformerBlock,
        )

        if isinstance(module, FluxSingleTransformerBlock):
            return TransformerBlockStructLayout(
                parallel=True,
                norm_type="ada_norm_zero_single",
                add_norm_type="ada_norm_zero_single",
                pre_attn_norms=(module.norm,),
                pre_attn_norm_rnames=("norm",),
                attns=(module.attn,),
                attn_rnames=("attn",),
                pre_attn_add_norms=(),
                pre_attn_add_norm_rnames=(),
                pre_ffn_norm=module.norm,
                pre_ffn_norm_rname="norm",
                ffn=module,
                ffn_rname="",
            )
        if isinstance(module, FluxTransformerBlock):
            return TransformerBlockStructLayout(
                parallel=False,
                norm_type="ada_norm_zero",
                add_norm_type="ada_norm_zero",
                pre_attn_norms=(module.norm1,),
                pre_attn_norm_rnames=("norm1",),
                attns=(module.attn,),
                attn_rnames=("attn",),
                pre_attn_add_norms=(module.norm1_context,),
                pre_attn_add_norm_rnames=("norm1_context",),
                pre_ffn_norm=module.norm2,
                pre_ffn_norm_rname="norm2",
                ffn=module.ff,
                ffn_rname="ff",
                pre_add_ffn_norm=module.norm2_context,
                pre_add_ffn_norm_rname="norm2_context",
                add_ffn=module.ff_context,
                add_ffn_rname="ff_context",
            )
        return None

    def feed_forward_layout(self, module):
        import torch.nn as nn
        from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

        from deepcompressor.nn.patch.linear import ConcatLinear, ShiftedLinear

        if not isinstance(module, FluxSingleTransformerBlock):
            return super().feed_forward_layout(module)
        if not isinstance(module.proj_out, ConcatLinear) or len(module.proj_out.linears) != 2:
            raise TypeError("Flux single-stream proj_out must be a two-way ConcatLinear")
        layer_2 = module.proj_out.linears[1]
        if isinstance(layer_2, ShiftedLinear):
            down_proj, down_rname, act_type = layer_2.linear, "proj_out.linears.1.linear", "gelu_shifted"
        else:
            down_proj, down_rname, act_type = layer_2, "proj_out.linears.1", "gelu"
        if not isinstance(down_proj, nn.Linear):
            raise TypeError(f"Flux single-stream down projection must be Linear, got {type(down_proj)}")
        return FeedForwardStructLayout(
            module=nn.Sequential(module.proj_mlp, module.act_mlp, layer_2),
            up_projs=(module.proj_mlp,),
            up_proj_rnames=("proj_mlp",),
            down_proj=down_proj,
            down_proj_rname=down_rname,
            act_type=act_type,
        )


model_plugin_registry.register(FluxPlugin)
