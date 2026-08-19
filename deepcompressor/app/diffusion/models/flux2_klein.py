# -*- coding: utf-8 -*-
"""Flux2 Klein diffusion model plugin."""

import dataclasses
import typing as tp
from dataclasses import dataclass, field

import torch.nn as nn

from deepcompressor.backend.nunchaku.specs import FLUX2_EXPORT_SPEC
from deepcompressor.nn.struct.base import BaseModuleStruct
from deepcompressor.utils.common import join_name

from ..nn.struct import DiffusionModuleStruct, DualBlockDiTStruct
from .base import (
    AttentionStructLayout,
    DiffusionModelPlugin,
    FeedForwardStructLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)
from .flux import JOINT_ATTENTION_CACHE_LAYOUT, single_stream_block_cache_layout
from .layouts import DEFAULT_BLOCK_REPLAY_LAYOUT


@dataclass(kw_only=True)
class Flux2Struct(DualBlockDiTStruct):
    """Flux2 Klein hoists the per-block modulation layers up to the model level."""

    module: nn.Module = field(repr=False, kw_only=False)
    modulation_modules: list[nn.Module] = field(repr=False, default_factory=list)
    modulation_rnames: list[str] = field(repr=False, default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.modulation_names = [join_name(self.name, rn) for rn in self.modulation_rnames]
        for idx, (mod_module, mod_rname) in enumerate(
            zip(self.modulation_modules, self.modulation_rnames, strict=True)
        ):
            mod_name = self.modulation_names[idx]
            self.pre_module_structs.setdefault(
                mod_name,
                DiffusionModuleStruct(
                    module=mod_module,
                    parent=self,
                    fname="modulation",
                    rname=mod_rname,
                    rkey=self.time_embed_rkey,
                    idx=idx,
                ),
            )

    @staticmethod
    def _default_construct(
        module: tp.Any,
        /,
        parent: tp.Optional[BaseModuleStruct] = None,
        fname: str = "",
        rname: str = "",
        rkey: str = "",
        idx: int = 0,
        **kwargs,
    ) -> "Flux2Struct":
        return Flux2Struct(
            module=module,
            parent=parent,
            fname=fname,
            idx=idx,
            rname=rname,
            rkey=rkey,
            input_embed=module.x_embedder,
            input_embed_rname="x_embedder",
            time_embed=module.time_guidance_embed,
            time_embed_rname="time_guidance_embed",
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
            modulation_modules=[
                module.double_stream_modulation_img,
                module.double_stream_modulation_txt,
                module.single_stream_modulation,
            ],
            modulation_rnames=[
                "double_stream_modulation_img",
                "double_stream_modulation_txt",
                "single_stream_modulation",
            ],
        )


class Flux2KleinPlugin(DiffusionModelPlugin):
    names = (
        "flux2-klein",
        "flux2-klein-distilled",
        "flux2-klein-9b",
        "flux2-klein-9b-distilled",
    )
    family = "flux2"
    automatic_graph_transforms = True
    export_spec = FLUX2_EXPORT_SPEC

    _graph_specs = {
        "flux2-klein": "flux2-klein.graph.yaml",
        "flux2-klein-distilled": "flux2-klein.graph.yaml",
        "flux2-klein-9b": "flux2-klein-9b.graph.yaml",
    }

    _paths = {
        "flux2-klein": "black-forest-labs/FLUX.2-klein-base-4B",
        "flux2-klein-distilled": "black-forest-labs/FLUX.2-klein-4B",
        "flux2-klein-9b": "black-forest-labs/FLUX.2-klein-base-9B",
        "flux2-klein-9b-distilled": "black-forest-labs/FLUX.2-klein-9B",
    }

    def build_device(self, cfg):
        return "cpu"

    def automatic_graph_spec_path(self, cfg):
        filename = self._graph_specs.get(cfg.name)
        return f"configs/graph/{filename}" if filename else ""

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

        from .flux import resolve_local_hf_snapshot

        path = cfg.path or self._paths.get(cfg.name)
        if not path:
            raise ValueError(f"Path for {cfg.name} is not specified.")
        if path.startswith("black-forest-labs/"):
            local_snapshot = resolve_local_hf_snapshot(path)
            if local_snapshot is not None:
                print(f"[flux2-klein] using local snapshot: {local_snapshot}", flush=True)
                path = str(local_snapshot)
        pipeline = Flux2KleinPipeline.from_pretrained(
            path, torch_dtype=dtype, local_files_only=True
        )
        return self.finalize_pipeline(
            pipeline, cfg, device=device, apply_patches=apply_patches
        )

    def model_types(self):
        from diffusers.models import Flux2Transformer2DModel

        return (Flux2Transformer2DModel,)

    def pipeline_types(self):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

        return (Flux2KleinPipeline,)

    def block_types(self):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2SingleTransformerBlock,
            Flux2TransformerBlock,
        )

        return (Flux2TransformerBlock, Flux2SingleTransformerBlock)

    def attention_types(self):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2Attention,
            Flux2ParallelSelfAttention,
        )

        return (Flux2Attention, Flux2ParallelSelfAttention)

    def feed_forward_types(self):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2FeedForward,
            Flux2SingleTransformerBlock,
        )

        return (Flux2FeedForward, Flux2SingleTransformerBlock)

    def activation_cache_layout(self, module):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2Attention,
            Flux2SingleTransformerBlock,
        )

        if isinstance(module, Flux2SingleTransformerBlock):
            return single_stream_block_cache_layout("temb_mod")
        if isinstance(module, Flux2Attention):
            return JOINT_ATTENTION_CACHE_LAYOUT
        return super().activation_cache_layout(module)

    def block_replay_layout(self, module):
        # Flux2 hands each block its modulation already resolved, per stream and per sample,
        # rather than the timestep embedding every block shares.
        return dataclasses.replace(
            DEFAULT_BLOCK_REPLAY_LAYOUT,
            activation_kwargs=(
                *DEFAULT_BLOCK_REPLAY_LAYOUT.activation_kwargs,
                "temb_mod",
                "temb_mod_img",
                "temb_mod_txt",
            ),
        )

    def split_fused_projections(self, module):
        from diffusers.models.transformers.transformer_flux2 import Flux2ParallelSelfAttention

        from deepcompressor.nn.patch.linear import ConcatLinear, SplitOutputLinear

        if not isinstance(module, Flux2ParallelSelfAttention):
            return False
        # A parallel block runs attention and the MLP off one projection, whose output holds
        # queries, keys, values and the MLP's gate and up parts end to end.
        inner_dim, fused = module.inner_dim, module.to_qkv_mlp_proj
        mlp_gate_up = fused.out_features - 3 * inner_dim
        module.to_qkv_mlp_proj = SplitOutputLinear.from_linear(fused, [inner_dim, inner_dim, inner_dim, mlp_gate_up])
        # Its output projection likewise reads the attention output and the MLP output together.
        module.to_out = ConcatLinear.from_linear(module.to_out, [inner_dim])
        return True

    def struct_classes(self):
        return (Flux2Struct,)

    def struct_factory(self, kind):
        if kind == "model":
            return Flux2Struct._default_construct
        return None

    def attention_layout(self, module, *, parent=None):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2ParallelSelfAttention,
            Flux2SingleTransformerBlock,
        )

        from deepcompressor.nn.patch.linear import ConcatLinear, SplitOutputLinear

        if isinstance(module, Flux2ParallelSelfAttention):
            # The single-stream block computes QKV and the MLP input in one split projection,
            # and folds the attention output back through the first half of ``to_out``.
            if not isinstance(module.to_qkv_mlp_proj, SplitOutputLinear):
                raise TypeError("Flux2 parallel self-attention input projection must be a SplitOutputLinear")
            linears = module.to_qkv_mlp_proj.linears
            layout = AttentionStructLayout(
                q_proj=linears[0],
                q_proj_rname="to_qkv_mlp_proj.linears.0",
                k_proj=linears[1],
                k_proj_rname="to_qkv_mlp_proj.linears.1",
                v_proj=linears[2],
                v_proj_rname="to_qkv_mlp_proj.linears.2",
                with_rope=True,
            )
        else:
            layout = super().attention_layout(module, parent=parent)
            if layout is None:
                return None
            layout = dataclasses.replace(layout, with_rope=True)
        if layout.o_proj is not None:
            return layout
        if parent is None or not isinstance(parent.module, Flux2SingleTransformerBlock):
            return layout
        to_out = parent.module.attn.to_out
        if not isinstance(to_out, ConcatLinear) or len(to_out.linears) != 2:
            raise TypeError("Flux2 single-stream to_out must be a two-way ConcatLinear")
        return dataclasses.replace(
            layout, o_proj=to_out.linears[0], o_proj_rname=".attn.to_out.linears.0"
        )

    def transformer_block_layout(self, module):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2SingleTransformerBlock,
            Flux2TransformerBlock,
        )

        if isinstance(module, Flux2SingleTransformerBlock):
            return TransformerBlockStructLayout(
                parallel=True,
                norm_type="layer_norm",
                add_norm_type="layer_norm",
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
        if isinstance(module, Flux2TransformerBlock):
            return TransformerBlockStructLayout(
                parallel=False,
                norm_type="layer_norm",
                add_norm_type="layer_norm",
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
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2FeedForward,
            Flux2SingleTransformerBlock,
        )

        from deepcompressor.nn.patch.linear import ConcatLinear, ShiftedLinear, SplitOutputLinear

        if isinstance(module, Flux2FeedForward):
            up_proj = module.linear_in
            up_projs = tuple(up_proj.linears) if isinstance(up_proj, SplitOutputLinear) else (up_proj,)
            up_rnames = (
                tuple(f"linear_in.linears.{index}" for index in range(len(up_projs)))
                if isinstance(up_proj, SplitOutputLinear)
                else ("linear_in",)
            )
            return FeedForwardStructLayout(
                module=module,
                up_projs=up_projs,
                up_proj_rnames=up_rnames,
                down_proj=module.linear_out,
                down_proj_rname="linear_out",
                act_type="swish_glu",
            )
        if not isinstance(module, Flux2SingleTransformerBlock):
            return super().feed_forward_layout(module)
        psa = module.attn
        if not isinstance(psa.to_qkv_mlp_proj, SplitOutputLinear) or len(psa.to_qkv_mlp_proj.linears) != 4:
            raise TypeError("Flux2 single-stream input projection must be a four-way SplitOutputLinear")
        if not isinstance(psa.to_out, ConcatLinear) or len(psa.to_out.linears) != 2:
            raise TypeError("Flux2 single-stream output projection must be a two-way ConcatLinear")
        layer_2 = psa.to_out.linears[1]
        if isinstance(layer_2, ShiftedLinear):
            down_proj = layer_2.linear
            down_rname = "attn.to_out.linears.1.linear"
            act_type = "swish_glu_shifted"
        else:
            down_proj = layer_2
            down_rname = "attn.to_out.linears.1"
            act_type = "swish_glu"
        if not isinstance(down_proj, nn.Linear):
            raise TypeError(f"Flux2 single-stream down projection must be Linear, got {type(down_proj)}")
        return FeedForwardStructLayout(
            module=nn.Sequential(psa.to_qkv_mlp_proj.linears[3], psa.mlp_act_fn, layer_2),
            up_projs=(psa.to_qkv_mlp_proj.linears[3],),
            up_proj_rnames=("attn.to_qkv_mlp_proj.linears.3",),
            down_proj=down_proj,
            down_proj_rname=down_rname,
            act_type=act_type,
        )


model_plugin_registry.register(Flux2KleinPlugin)
