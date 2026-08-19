# -*- coding: utf-8 -*-
"""MiniMax-H3 omni transformer plugin.

H3 generates audio-synchronised video from one packed sequence carrying all three modalities. What
makes it unusual for this codebase is that the modalities are *not* separate streams: the attention
and the feed-forward hold no modality-specific structure at all, so a block is plain single-stream
and there is nothing for the ``add_*`` roles to point at. What is per-modality lives in two places
only -- the input and output projections, and the AdaLN table.

That table is the other thing worth naming. ``adaln_proj.linear`` projects the time embedding to
``6 * hidden_size * 3`` -- six modulation terms for each of the three modalities -- which at 2688 x
96768 is roughly 260M parameters in every one of the 50 blocks, about 13B of the model's 33B. It is
by far the largest weight here and it is not an attention or feed-forward projection, so it reaches
quantization through the ``transformer_mod`` role, the same one QwenImage uses for modulation kept
outside the norms.

The token refiner is a second, shorter stack of the same shape. Its blocks carry no AdaLN, and the
model layout reports them alongside the main blocks so their projections are not skipped.
"""

import math
import typing as tp

import torch
import torch.nn as nn

from .base import (
    ActivationCacheLayout,
    BlockReplayLayout,
    CachedActivation,
    CachedArgument,
    DiffusionModelPlugin,
    DiTModelStructLayout,
    ExtraModuleLayout,
    TransformerBlockStructLayout,
    model_plugin_registry,
)

__all__ = ["MiniMaxH3Plugin"]




def _split_video_tiles(input_len: int, tile_size: int, overlap_min: int, ratio: int):
    """ComfyUI's tile split (comfy/ldm/minimax/vae.py): every tile is full-sized and the
    overlaps absorb the remainder, so seams get a wide blend instead of a narrow strip."""
    if tile_size >= input_len:
        return [0], [input_len], []
    count = math.ceil(input_len / tile_size)
    while True:
        overlaps = [overlap_min] * (count - 1)
        remaining = tile_size * count - sum(overlaps) - input_len
        if remaining < 0:
            count += 1
        else:
            break
    for i in range(remaining // ratio):
        overlaps[i % (count - 1)] += ratio
    starts = [0]
    for i in range(count - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * count, overlaps


def _blend_video_tiles(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
    """Linear feather across the overlap, ComfyUI's math verbatim."""
    extent = min(a.shape[dim], b.shape[dim], extent)
    positions = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    weight_b = (positions / extent).view(shape)
    slice_a = [slice(None)] * a.ndim
    slice_a[dim] = slice(-extent, None)
    slice_b = [slice(None)] * b.ndim
    slice_b[dim] = slice(0, extent)
    blended = a[tuple(slice_a)] * (1 - weight_b) + b[tuple(slice_b)] * weight_b
    if extent < b.shape[dim]:
        rest = [slice(None)] * b.ndim
        rest[dim] = slice(extent, None)
        return torch.cat([blended, b[tuple(rest)]], dim=dim)
    return blended


def _tiled_video_decode(
    decode_one: tp.Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    *,
    ratio: int,
    tile_px: int = 256,
    overlap_px: int = 64,
) -> torch.Tensor:
    """Decode latents in spatial tiles and feather the seams.

    ``decode_one`` maps one latent tile to pixels; the time axis is its business (the H3
    decoder chunks it internally). Tiles are blended in float32 -- the feather is a convex
    combination and half-precision accumulation would put its rounding on the seam, the one
    place the eye looks for a defect -- and the result is cast back to the tile dtype.
    """
    height, width = z.shape[-2] * ratio, z.shape[-1] * ratio
    y_idx, y_len, y_ov = _split_video_tiles(height, tile_px, overlap_px, ratio)
    x_idx, x_len, x_ov = _split_video_tiles(width, tile_px, overlap_px, ratio)
    rows = []
    for i_pos, i_len in zip(y_idx, y_len):
        row = []
        for j_pos, j_len in zip(x_idx, x_len):
            tile = z[..., i_pos // ratio : (i_pos + i_len) // ratio, j_pos // ratio : (j_pos + j_len) // ratio]
            row.append(decode_one(tile).float())
            if tile.device.type == "cuda":
                torch.cuda.empty_cache()
        rows.append(row)
    dtype = None
    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend_video_tiles(rows[i - 1][j], tile, y_ov[i - 1], dim=-2)
            if j > 0:
                tile = _blend_video_tiles(row[j - 1], tile, x_ov[j - 1], dim=-1)
            if i < len(rows) - 1:
                tile = tile[..., : -y_ov[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, : -x_ov[j]]
            result_row.append(tile)
        result_rows.append(torch.cat(result_row, dim=-1))
    return torch.cat(result_rows, dim=-2)


#: One packed sequence in, one tensor out. `channels_dim` is left unset so it is taken from the
#: first tensor the module is given, which is what the sequence layout needs.
SINGLE_STREAM_ATTENTION_CACHE_LAYOUT = ActivationCacheLayout(
    inputs={"hidden_states": CachedActivation()},
    outputs=CachedActivation(),
)

class MiniMaxH3Plugin(DiffusionModelPlugin):
    names = ("minimax-h3*",)
    family = "minimax-h3"

    def default_task(self, name: str) -> str:
        return "text-to-video"

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        """Build H3, which ships as a modular pipeline rather than a `DiffusionPipeline`.

        Modular pipelines separate the config from the weights, which is what makes the two
        stages affordable: collection loads everything it needs to generate, while quantization
        loads the denoiser alone -- 62 GiB instead of 135 GiB, once per rank.

        Sharding is applied per component rather than to the whole load. Only the denoiser and
        the text encoder are too big for one card, and the small ones cannot be sharded anyway:
        the audio VAE declares no `_no_split_modules`, so asking accelerate to split it is an
        error. They are placed whole instead.
        """
        from diffusers.modular_pipelines import MiniMaxH3ModularPipeline

        pipeline = MiniMaxH3ModularPipeline.from_pretrained(cfg.path or "MiniMaxAI/MiniMax-H3")
        names = list(getattr(cfg, "components", []) or []) or None
        if names is None:
            # transformer_ref serves the reference-conditioned tasks, which nothing here runs.
            names = [n for n in pipeline.component_names if n != "transformer_ref"]
        device_map = getattr(cfg, "device_map", "")
        shardable = [n for n in ("transformer", "text_encoder") if n in names]
        rest = [n for n in names if n not in shardable]
        if device_map and shardable:
            print(f"[pipeline] sharding {shardable} with device_map={device_map}", flush=True)
            pipeline.load_components(names=shardable, torch_dtype=dtype, device_map=device_map)
            if rest:
                pipeline.load_components(names=rest, torch_dtype=dtype)
                self._place_small_components(pipeline, rest, device)
        else:
            pipeline.load_components(names=names, torch_dtype=dtype)
        # `pipeline.blocks` hands out a deepcopy, so dropping a stage has to go through the
        # storage behind it; popping from the copy silently does nothing.
        for name in getattr(cfg, "skip_blocks", []) or []:
            stages = getattr(getattr(pipeline, "_blocks", None), "sub_blocks", None)
            if stages is None or name not in stages:
                raise ValueError(
                    f"asked to skip the {name} stage, which {cfg.name} does not have; "
                    f"it has {list(stages) if stages is not None else 'no stages'}"
                )
            stages.pop(name)
            if name in pipeline.blocks.sub_blocks:
                raise RuntimeError(f"the {name} stage survived being dropped")
            print(f"[pipeline] dropped the {name} stage", flush=True)
        self._ensure_mm_token_type_ids(pipeline)
        self._install_tiled_video_decode(pipeline)
        return self.finalize_pipeline(pipeline, cfg, device=device, apply_patches=apply_patches)

    @staticmethod
    def _install_tiled_video_decode(pipeline: tp.Any, tile_px: int = 256, overlap_px: int = 64) -> None:
        """Replace the video VAE's decode with the tiled, inference-mode version.

        The diffusers H3 decoder attends over the full frame, which does not fit one card
        at 1344x768, and every caller here decodes without gradients anyway. Wrapping the
        instance keeps the ``decode(z, return_dict=...)`` contract, so the pipeline's own
        decode stage and any hand-rolled caller both go through the tiles. A frame at or
        under one tile decodes exactly as before, minus the autograd graph.
        """
        vae = getattr(pipeline, "vae", None)
        original = getattr(vae, "decode", None)
        if vae is None or original is None or getattr(vae, "_tiled_video_decode_installed", False):
            return
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import DecoderOutput

        # 16 pixels per latent cell; the config does not name it, the architecture fixes it.
        ratio = int(getattr(vae, "spatial_compression_ratio", 0) or 16)

        def decode(z: torch.Tensor, return_dict: bool = True, **kwargs):
            # The pipeline keeps parts of this VAE in float32 and bridges with autocast;
            # decoding without it trips a bfloat16-input-float-bias conv. Mirror the
            # bridge here so the wrapper works wherever the original worked.
            dtype = next(vae.parameters()).dtype

            def decode_one(tile: torch.Tensor) -> torch.Tensor:
                with torch.autocast(tile.device.type, torch.float16, enabled=tile.device.type == "cuda"):
                    return original(tile.to(dtype=dtype), return_dict=False, **kwargs)[0]

            with torch.inference_mode():
                sample = _tiled_video_decode(
                    decode_one,
                    z,
                    ratio=ratio,
                    tile_px=tile_px,
                    overlap_px=overlap_px,
                ).to(dtype)
            if return_dict:
                return DecoderOutput(sample=sample)
            return (sample,)

        vae.decode = decode
        vae._tiled_video_decode_installed = True
        print(f"[pipeline] video decode tiled at {tile_px}px with {overlap_px}px feather", flush=True)

    @staticmethod
    def _place_small_components(pipeline, names, device) -> None:
        """Put the unshardable components on the device, one at a time.

        The pipeline as a whole cannot be moved once part of it is sharded, and these were
        loaded without a map, so they would otherwise sit on the host while the rest of the
        model runs on the cards.
        """
        target = torch.device(device if torch.device(device).type != "cpu" else "cuda:0")
        for name in names:
            if name in ("vae", "audio_vae"):
                # Left on the host: calibration stops at the latents, and ten gigabytes of decoder
                # on the card the sharding already filled is what pushes it over.
                continue
            component = getattr(pipeline, name, None)
            if isinstance(component, nn.Module) and not hasattr(component, "_hf_hook"):
                component.to(target)



    @staticmethod
    def _ensure_mm_token_type_ids(pipeline) -> None:
        """Give the processor the token-type helper H3's encoder calls, when transformers has none.

        The encoder asks its `Qwen3VLProcessor` for `create_mm_token_type_ids`, which no released
        transformers provides -- 5.15, the newest, still only computes the same tensor inside
        `__call__` under `return_mm_token_type_ids`, and 5.2 (installed) does the same. This is
        diffusers' H3 support written against an unreleased transformers.

        The semantics are stated where it is used: 0 for text, 1 for an image pad, 2 for a video
        pad, read off the vision pad ids. Calibration prompts are text only, so every id here is
        0 either way, but the mapping is written out in full so a run that does condition on an
        image or a video gets the layout Qwen3-VL's rotary embedding expects rather than zeros.
        """
        processor = getattr(pipeline, "processor", None)
        if processor is None or hasattr(processor, "create_mm_token_type_ids"):
            return
        tokenizer = getattr(processor, "tokenizer", None)
        image_id = getattr(processor, "image_token_id", None)
        video_id = getattr(processor, "video_token_id", None)
        if image_id is None and tokenizer is not None:
            image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if video_id is None and tokenizer is not None:
            video_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if image_id is None or video_id is None:
            return

        def create_mm_token_type_ids(batch):
            return [
                [2 if token == video_id else 1 if token == image_id else 0 for token in sequence]
                for sequence in batch
            ]

        processor.create_mm_token_type_ids = create_mm_token_type_ids
        print("[pipeline] gave the processor create_mm_token_type_ids (transformers has none)", flush=True)

    #: What the modular blocks accept. Anything else is dropped rather than passed through: the
    #: shared calibration path builds its kwargs for image pipelines, and H3 takes neither a
    #: guidance scale nor a caption-cleaning flag.
    _CALL_INPUTS = frozenset(
        {
            "prompt", "generator", "height", "width", "num_frames", "num_inference_steps",
            "image", "last_image", "references", "latents", "audio_latents", "attention_kwargs",
            "output_type",
        }
    )

    def prepare_calib_inputs(self, model, batch):
        """Reshape the shared calibration call into the one H3 accepts.

        Two differences from an image pipeline. H3 packs one request into one sequence, so the
        prompt is a single string rather than a batch, and the blocks declare their own input
        names -- passing the extras the shared path assembles would be passing arguments that
        do not exist.
        """
        call = {k: v for k, v in batch.items() if k in self._CALL_INPUTS}
        for key in ("prompt", "generator"):
            value = call.get(key)
            if isinstance(value, (list, tuple)):
                if len(value) != 1:
                    raise ValueError(
                        f"MiniMax-H3 takes one request at a time, got {len(value)} {key}s; "
                        "set eval.batch_size to 1"
                    )
                call[key] = value[0]
        # What calibration records is the denoiser's own input, so a run that drops the decode
        # stage asks for what the denoise stage produced. `output_type="latent"` is not the way
        # to say this -- the decode stage rejects it and tells you to leave the stage out.
        blocks = getattr(model, "blocks", None)
        stages = getattr(blocks, "sub_blocks", {}) if blocks is not None else {}
        call["output"] = "videos" if "decode" in stages else "latents"
        return call

    def model_types(self) -> tuple[type[nn.Module], ...]:
        from diffusers.models import MiniMaxH3Transformer3DModel

        return (MiniMaxH3Transformer3DModel,)

    def block_types(self) -> tuple[type[nn.Module], ...]:
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3TokenRefinerBlock,
            MiniMaxH3TransformerBlock,
        )

        return (MiniMaxH3TransformerBlock, MiniMaxH3TokenRefinerBlock)

    def attention_types(self) -> tuple[type[nn.Module], ...]:
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

        return (MiniMaxH3Attention,)



    def activation_cache_layout(self, module):
        """What to cache around an H3 attention.

        Single-stream: the packed sequence goes in and one tensor comes out, so the joint layout
        the dual-stream models use does not describe it.
        """
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

        if isinstance(module, MiniMaxH3Attention):
            return SINGLE_STREAM_ATTENTION_CACHE_LAYOUT
        return super().activation_cache_layout(module)

    def block_replay_layout(self, module):
        """How an H3 block is called back from cached activations.

        The stack is single-stream over a packed sequence, so the default dual-stream layout does
        not describe it: a block here takes the stream plus the three values the whole stack
        shares, and returns one tensor.
        """
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3TokenRefinerBlock,
            MiniMaxH3TransformerBlock,
        )

        if isinstance(module, MiniMaxH3TransformerBlock):
            return BlockReplayLayout(
                args=(
                    ("hidden_states", CachedArgument.STREAMED),
                    ("temb", CachedArgument.CARRIED),
                    ("adaln_indices", CachedArgument.CARRIED),
                    ("rotary_emb", CachedArgument.CARRIED),
                ),
                outputs=("hidden_states",),
                activation_kwargs=("hidden_states",),
            )
        if isinstance(module, MiniMaxH3TokenRefinerBlock):
            # The refiner carries no AdaLN, so it is handed the stream and nothing else.
            return BlockReplayLayout(
                args=(("hidden_states", CachedArgument.STREAMED),),
                outputs=("hidden_states",),
                activation_kwargs=("hidden_states",),
            )
        return None

    def dit_model_layout(self, module):
        if not isinstance(module, self.model_types()):
            return None
        return DiTModelStructLayout(
            input_embed=module.proj_in,
            input_embed_rname="proj_in",
            time_embed=module.time_embedder,
            time_embed_rname="time_embedder",
            text_embed=module.context_embedder,
            text_embed_rname="context_embedder",
            transformer_blocks=module.transformer_blocks,
            transformer_blocks_rname="transformer_blocks",
            # The refiner is a second stack of the same block shape. Reporting it as the single-block
            # family is what keeps its attention and feed-forward projections from being skipped.
            single_transformer_blocks=module.token_refiner.refiner_blocks,
            single_transformer_blocks_rname="token_refiner.refiner_blocks",
            norm_out=module.norm_out,
            norm_out_rname="norm_out",
            proj_out=module.proj_out,
            proj_out_rname="proj_out",
            # Audio enters and leaves through projections of its own. They take the same role keys
            # as their video counterparts, so the role table treats both modalities alike.
            extras=(
                ExtraModuleLayout(module.audio_proj_in, "audio_proj_in", "input_embed"),
                ExtraModuleLayout(module.audio_proj_out, "audio_proj_out", "output_embed", post=True),
            ),
        )

    def transformer_block_layout(self, module):
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3TokenRefinerBlock,
            MiniMaxH3TransformerBlock,
        )

        if isinstance(module, MiniMaxH3TransformerBlock):
            return TransformerBlockStructLayout(
                parallel=False,
                norm_type="rms_norm",
                add_norm_type="rms_norm",
                pre_attn_norms=(module.norm1,),
                pre_attn_norm_rnames=("norm1",),
                attns=(module.attn,),
                attn_rnames=("attn",),
                pre_attn_add_norms=(),
                pre_attn_add_norm_rnames=(),
                pre_ffn_norm=module.norm2,
                pre_ffn_norm_rname="norm2",
                ffn=module.ff,
                ffn_rname="ff",
                # `adaln_proj` sits outside the norms and holds most of the model's parameters.
                mod=module.adaln_proj,
                mod_rname="adaln_proj",
            )
        if isinstance(module, MiniMaxH3TokenRefinerBlock):
            return TransformerBlockStructLayout(
                parallel=False,
                norm_type="rms_norm",
                add_norm_type="rms_norm",
                pre_attn_norms=(module.norm1,),
                pre_attn_norm_rnames=("norm1",),
                attns=(module.attn,),
                attn_rnames=("attn",),
                pre_attn_add_norms=(),
                pre_attn_add_norm_rnames=(),
                pre_ffn_norm=module.norm2,
                pre_ffn_norm_rname="norm2",
                ffn=module.ff,
                ffn_rname="ff",
            )
        return None

    def attention_layout(self, module, *, parent: tp.Any = None):
        import dataclasses

        layout = super().attention_layout(module, parent=parent)
        if layout is None:
            return None
        # Three-dimensional MM-RoPE is applied to q and k. Nothing probes for that.
        return dataclasses.replace(layout, with_rope=True)


model_plugin_registry.register(MiniMaxH3Plugin)
