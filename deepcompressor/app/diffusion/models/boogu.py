# -*- coding: utf-8 -*-
"""Optional Boogu-Image diffusion model plugin."""

import sys
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

import torch.nn as nn
from omniconfig import configclass

from deepcompressor.backend.nunchaku.specs import BOOGU_EXPORT_SPEC
from deepcompressor.nn.struct.base import BaseModuleStruct
from deepcompressor.utils.common import join_name

from ..nn.struct import (
    DiffusionAttentionStruct,
    DiffusionBlockStruct,
    DiffusionModuleStruct,
    DiffusionTransformerBlockStruct,
    DualBlockDiTStruct,
    FusedQKVAttentionStruct,
)
from .base import AttentionStructLayout, DiffusionModelPlugin, model_plugin_registry


@configclass
@dataclass
class BooguCollectOptions:
    """What drawing calibration samples from Boogu needs to be told, and no other model does.

    Args:
        repo_root (`str`, *optional*, defaults to `"Boogu-Image"`):
            Where the Boogu-Image repository is checked out, since it is imported from there.
        images_path (`str`, *optional*, defaults to `""`):
            Root the dataset's image paths are resolved against.
        model_path (`str`, *optional*, defaults to `""`):
            Checkpoint to load, or `""` to use the pipeline's.
        local_files_only (`bool`, *optional*, defaults to `True`):
            Whether loading the checkpoint may reach the network.
        instruction_sequence_length (`int`, *optional*, defaults to `256`):
            Length the instruction features are padded to, which fixes the shape calibrated on.
        max_input_image_pixels (`int`, *optional*):
            Largest input image the pipeline accepts, in pixels.
        max_input_image_side_length (`int`, *optional*):
            Largest input image the pipeline accepts, along either side.
        seed (`int`, *optional*, defaults to `42`):
            Seed every sample is drawn with, or a negative number to seed each by its filename.
    """

    repo_root: str = "Boogu-Image"
    images_path: str = ""
    model_path: str = ""
    local_files_only: bool = True
    instruction_sequence_length: int = 256
    max_input_image_pixels: int = 2048 * 2048
    max_input_image_side_length: int = 2048 * 2
    seed: int = 42

_BOOGU_STREAM_PROJECTIONS = (
    "img_to_q",
    "img_to_k",
    "img_to_v",
    "instruct_to_q",
    "instruct_to_k",
    "instruct_to_v",
)


def _is_double_stream_processor(processor: tp.Any) -> bool:
    return processor is not None and all(hasattr(processor, name) for name in _BOOGU_STREAM_PROJECTIONS)


@dataclass(kw_only=True)
class BooguDoubleStreamAttentionStruct(DiffusionAttentionStruct):
    """Attention struct for Boogu's processor-owned dual-stream projections."""

    processor_owned_projections: tp.ClassVar[bool] = True
    out_proj_rkey: tp.ClassVar[str] = "img_out"
    add_out_proj_rkey: tp.ClassVar[str] = "txt_out"


@dataclass(kw_only=True)
class FusedBooguAttentionStruct(FusedQKVAttentionStruct):
    """Boogu dual-stream attention whose shared-input GQA projections are physically fused."""

    processor_owned_projections: tp.ClassVar[bool] = True
    out_proj_rkey: tp.ClassVar[str] = "img_out"
    add_out_proj_rkey: tp.ClassVar[str] = "txt_out"


@dataclass(kw_only=True)
class BooguTransformerBlockStruct(DiffusionTransformerBlockStruct):
    """Boogu block structure with explicit, uniformly keyed modulation modules."""

    modulation_modules: list[nn.Module] = field(repr=False, default_factory=list)
    modulation_rnames: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.mod_key = join_name(self.key, self.mod_rkey, sep="_")

    @classmethod
    def _get_default_key_map(cls) -> dict[str, set[str]]:
        key_map = {key: set(values) for key, values in super()._get_default_key_map().items()}
        for out_rkey in (
            BooguDoubleStreamAttentionStruct.out_proj_rkey,
            BooguDoubleStreamAttentionStruct.add_out_proj_rkey,
        ):
            out_key = join_name(cls.attn_rkey, out_rkey, sep="_")
            key_map.setdefault(cls.attn_rkey, set()).add(out_key)
            key_map.setdefault(out_rkey, set()).add(out_key)
            key_map.setdefault(out_key, set()).add(out_key)
        return key_map

    def named_key_modules(self):
        for idx, (module, rname) in enumerate(
            zip(self.modulation_modules, self.modulation_rnames, strict=True)
        ):
            for child_name, child in module.named_modules():
                if child_name and isinstance(child, (nn.Linear, nn.Conv2d)):
                    module_name = join_name(self.name, join_name(rname, child_name))
                    yield self.mod_key, module_name, child, self, f"modulation.{idx}.{child_name}"
        for attn_struct in self.attn_structs:
            yield from attn_struct.named_key_modules()
        if self.ffn_struct is not None:
            yield from self.ffn_struct.named_key_modules()
        if self.add_ffn_struct is not None:
            yield from self.add_ffn_struct.named_key_modules()

    @classmethod
    def construct(cls, module, /, parent=None, fname="", rname="", rkey="", idx=0, **kwargs):
        double_stream_cls, single_stream_cls = _boogu_block_types()
        if double_stream_cls is not None and isinstance(module, double_stream_cls):
            modulation_modules = [
                module.img_norm1,
                module.img_norm2,
                module.img_norm3,
                module.instruct_norm1,
                module.instruct_norm2,
            ] if module.modulation else []
            modulation_rnames = [
                "img_norm1",
                "img_norm2",
                "img_norm3",
                "instruct_norm1",
                "instruct_norm2",
            ] if module.modulation else []
            return cls(
                module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey,
                parallel=False,
                pre_attn_norms=[module.img_norm1, module.img_norm3],
                pre_attn_add_norms=[module.instruct_norm1, None],
                attns=[module.img_instruct_attn, module.img_self_attn],
                pre_ffn_norm=module.img_ffn_norm1,
                ffn=module.img_feed_forward,
                pre_add_ffn_norm=module.instruct_ffn_norm1,
                add_ffn=module.instruct_feed_forward,
                pre_attn_norm_rnames=["img_norm1", "img_norm3"],
                pre_attn_add_norm_rnames=["instruct_norm1", ""],
                attn_rnames=["img_instruct_attn", "img_self_attn"],
                pre_ffn_norm_rname="img_ffn_norm1",
                ffn_rname="img_feed_forward",
                pre_add_ffn_norm_rname="instruct_ffn_norm1",
                add_ffn_rname="instruct_feed_forward",
                norm_type="ada_norm_zero" if module.modulation else "rms_norm",
                add_norm_type="ada_norm_zero" if module.modulation else "rms_norm",
                modulation_modules=modulation_modules,
                modulation_rnames=modulation_rnames,
            )
        if single_stream_cls is not None and isinstance(module, single_stream_cls):
            modulation_modules = [module.norm1] if module.modulation else []
            modulation_rnames = ["norm1"] if module.modulation else []
            return cls(
                module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey,
                parallel=False,
                pre_attn_norms=[module.norm1],
                pre_attn_add_norms=[None],
                attns=[module.attn],
                pre_ffn_norm=module.ffn_norm1,
                ffn=module.feed_forward,
                pre_add_ffn_norm=None,
                add_ffn=None,
                pre_attn_norm_rnames=["norm1"],
                pre_attn_add_norm_rnames=[""],
                attn_rnames=["attn"],
                pre_ffn_norm_rname="ffn_norm1",
                ffn_rname="feed_forward",
                pre_add_ffn_norm_rname="",
                add_ffn_rname="",
                norm_type="ada_norm_zero" if module.modulation else "rms_norm",
                add_norm_type="ada_norm_zero" if module.modulation else "rms_norm",
                modulation_modules=modulation_modules,
                modulation_rnames=modulation_rnames,
            )
        raise NotImplementedError(f"Unsupported Boogu transformer block type: {type(module)}")


@dataclass(kw_only=True)
class BooguStruct(DualBlockDiTStruct):
    """Struct for Boogu-Image's refiner, double-stream, and single-stream transformer."""

    module: nn.Module = field(repr=False, kw_only=False)
    transformer_block_struct_cls: tp.ClassVar[type[DiffusionTransformerBlockStruct]] = BooguTransformerBlockStruct
    single_transformer_block_struct_cls: tp.ClassVar[type[DiffusionTransformerBlockStruct]] = BooguTransformerBlockStruct
    context_refiner: nn.ModuleList = field(repr=False)
    noise_refiner: nn.ModuleList = field(repr=False)
    ref_image_refiner: nn.ModuleList = field(repr=False)
    ref_image_embed: nn.Linear = field(repr=False)
    refiner_block_structs: list[DiffusionTransformerBlockStruct] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        groups = (
            ("context_refiner", self.context_refiner),
            ("noise_refiner", self.noise_refiner),
            ("ref_image_refiner", self.ref_image_refiner),
        )
        self.refiner_block_structs = []
        for group_name, modules in groups:
            names = [join_name(self.name, f"{group_name}.{idx}") for idx in range(len(modules))]
            setattr(self, f"{group_name}_names", names)
            for idx, block in enumerate(modules):
                self.refiner_block_structs.append(
                    self.transformer_block_struct_cls.construct(
                        block,
                        parent=self,
                        fname=group_name,
                        rname=f"{group_name}.{idx}",
                        rkey=self.transformer_block_rkey,
                        idx=idx,
                    )
                )
        ref_embed_name = join_name(self.name, "ref_image_patch_embedder")
        self.ref_image_embed_name = ref_embed_name
        self.pre_module_structs[ref_embed_name] = DiffusionModuleStruct(
            self.ref_image_embed,
            parent=self,
            fname="ref_image_embed",
            rname="ref_image_patch_embedder",
            rkey=self.input_embed_rkey,
        )

    @property
    def num_blocks(self) -> int:
        return len(self.block_structs)

    @property
    def block_structs(self) -> list[DiffusionTransformerBlockStruct]:
        return [*self.refiner_block_structs, *self.transformer_block_structs, *self.single_transformer_block_structs]

    @property
    def block_names(self) -> list[str]:
        return [block.name for block in self.block_structs]

    def _get_iter_block_activations_args(
        self, **input_kwargs
    ) -> tuple[list[nn.Module], list[DiffusionModuleStruct | DiffusionBlockStruct], list[bool], list[bool]]:
        layers: list[nn.Module] = []
        structs: list[DiffusionBlockStruct] = []
        uses: list[bool] = []
        offset = 0
        for modules in (
            self.context_refiner,
            self.noise_refiner,
            self.ref_image_refiner,
            self.transformer_blocks,
            self.single_transformer_blocks,
        ):
            count = len(modules)
            layers.extend(modules)
            structs.extend(self.block_structs[offset : offset + count])
            uses.extend([False] + [True] * (count - 1) if count else [])
            offset += count
        return layers, structs, [False] * len(layers), uses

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
    ) -> "BooguStruct":
        return BooguStruct(
            module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey,
            input_embed=module.x_embedder,
            time_embed=module.time_caption_embed,
            text_embed=None,
            transformer_blocks=module.double_stream_layers,
            single_transformer_blocks=module.single_stream_layers,
            norm_out=module.norm_out,
            proj_out=None,
            input_embed_rname="x_embedder",
            time_embed_rname="time_caption_embed",
            text_embed_rname="",
            norm_out_rname="norm_out",
            proj_out_rname="",
            transformer_blocks_rname="double_stream_layers",
            single_transformer_blocks_rname="single_stream_layers",
            context_refiner=module.context_refiner,
            noise_refiner=module.noise_refiner,
            ref_image_refiner=module.ref_image_refiner,
            ref_image_embed=module.ref_image_patch_embedder,
        )


class BooguPlugin(DiffusionModelPlugin):
    names = ("boogu-image-*",)
    family = "boogu"
    automatic_graph_transforms = True
    export_spec = BOOGU_EXPORT_SPEC

    def block_replay_layout(self, module):
        """Which of a Boogu block's positional arguments are streams, and which are passed through.

        The default layout describes a dual-stream block taking ``hidden_states`` and
        ``encoder_hidden_states``. Boogu's blocks take neither name and are called entirely
        positionally, so the default's second entry does not find ``encoder_hidden_states`` among
        the keywords and falls back to reading position 1 -- which on a Boogu block is the
        attention mask. It was then recorded as a stream, meaning "absent, the previous block will
        supply it", and the replay called the block with no mask at all.

        Nothing about that is detectable by counting: the arity is right and every argument is
        present. It is the labelling that is wrong, and only the model can say what the labels are.
        """
        from .base import CachedArgument
        from .layouts import BlockReplayLayout

        self._ensure_importable()
        from boogu.models.transformers.transformer_boogu import (
            BooguImageDoubleStreamTransformerBlock,
        )

        if isinstance(module, BooguImageDoubleStreamTransformerBlock):
            # (img, instruct, img_mask, joint_mask, img_rope, rope, temb, enc_lens, lens)
            return BlockReplayLayout(
                args=(
                    ("img_hidden_states", CachedArgument.STREAMED),
                    ("instruct_hidden_states", CachedArgument.STREAMED),
                ),
                outputs=("img_hidden_states", "instruct_hidden_states"),
            )
        # Every other Boogu block is (hidden_states, attention_mask, image_rotary_emb, temb) and
        # returns the one stream it was handed.
        return BlockReplayLayout(
            args=(("hidden_states", CachedArgument.STREAMED),),
            outputs=("hidden_states",),
        )

    @staticmethod
    def _ensure_importable() -> None:
        repo_root = Path(__file__).resolve().parents[4]
        boogu_root = repo_root / "Boogu-Image"
        if boogu_root.is_dir() and str(boogu_root) not in sys.path:
            sys.path.insert(0, str(boogu_root))

    def check_requirements(self) -> None:
        self._ensure_importable()
        super().check_requirements()

    def build_pipeline(self, cfg, *, dtype, device, apply_patches=True):
        self._ensure_importable()
        from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel

        path = cfg.path or "Boogu/Boogu-Image-0.1-Edit-Turbo"
        model = BooguImageTransformer2DModel.from_pretrained(
            path, subfolder="transformer", torch_dtype=dtype, local_files_only=True
        )
        model.requires_grad_(False).eval()
        return self.finalize_pipeline(
            model, cfg, device=device, apply_patches=apply_patches
        )

    def post_build(self, model, cfg) -> None:
        for module in model.modules():
            if all(hasattr(module, name) for name in ("to_q", "to_k", "to_v")):
                module._deepcompressor_qkv_dispatch = "target_presence"
            processor = getattr(module, "processor", None)
            if processor is not None and all(
                hasattr(processor, name)
                for name in ("img_to_q", "img_to_k", "img_to_v", "instruct_to_q", "instruct_to_k", "instruct_to_v")
            ):
                processor._deepcompressor_qkv_dispatch = "target_presence"

    def collect_options_class(self):
        return BooguCollectOptions

    def build_calib_dataset(self, cfg, options=None):
        from .boogu_calib import get_dataset

        options = options or BooguCollectOptions()
        return get_dataset(cfg.data_path, options.images_path, max_dataset_size=cfg.num_samples)

    def collect_calib_samples(self, config, collect_config, dataset, options=None):
        from .boogu_calib import collect

        collect(config, collect_config, dataset, options or BooguCollectOptions())
        return True

    def model_types(self):
        self._ensure_importable()
        try:
            from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel
        except ImportError:
            return ()
        return (BooguImageTransformer2DModel,)

    def block_types(self):
        self._ensure_importable()
        try:
            from boogu.models.transformers.transformer_boogu import (
                BooguImageContextRefinerTransformerBlock,
                BooguImageDoubleStreamTransformerBlock,
                BooguImageNoiseRefinerTransformerBlock,
                BooguImageRefImgRefinerTransformerBlock,
                BooguImageSingleStreamTransformerBlock,
                BooguImageTransformerBlock,
            )
        except ImportError:
            return ()
        return (
            BooguImageTransformerBlock,
            BooguImageNoiseRefinerTransformerBlock,
            BooguImageRefImgRefinerTransformerBlock,
            BooguImageContextRefinerTransformerBlock,
            BooguImageSingleStreamTransformerBlock,
            BooguImageDoubleStreamTransformerBlock,
        )

    def feed_forward_types(self):
        self._ensure_importable()
        try:
            from boogu.models.transformers.block_lumina2 import LuminaFeedForward
        except ImportError:
            return ()
        return (LuminaFeedForward,)

    def struct_classes(self):
        return (BooguStruct,)

    def struct_factory(self, kind):
        if kind == "model":
            return BooguStruct._default_construct
        if kind == "transformer_block":
            return BooguTransformerBlockStruct.construct
        return None

    def feed_forward_layout(self, module):
        self._ensure_importable()
        try:
            from boogu.models.transformers.block_lumina2 import LuminaFeedForward
        except ImportError:
            LuminaFeedForward = None
        if LuminaFeedForward is not None and isinstance(module, LuminaFeedForward):
            raise RuntimeError(
                "LuminaFeedForward input projections must be fused before constructing the model struct"
            )
        return super().feed_forward_layout(module)

    def attention_layout(self, module, *, parent=None):
        processor = getattr(module, "processor", None)
        if not _is_double_stream_processor(processor):
            return super().attention_layout(module, parent=parent)
        # Boogu keeps both streams' projections on the processor rather than the attention module.
        fused_qkv_proj = getattr(processor, "img_to_qkv", None)
        fused_add_qkv_proj = getattr(processor, "instruct_to_qkv", None)
        return AttentionStructLayout(
            q_proj=processor.img_to_q,
            q_proj_rname="processor.img_to_q",
            k_proj=processor.img_to_k,
            k_proj_rname="processor.img_to_k",
            v_proj=processor.img_to_v,
            v_proj_rname="processor.img_to_v",
            o_proj=processor.img_out,
            o_proj_rname="processor.img_out",
            add_q_proj=processor.instruct_to_q,
            add_q_proj_rname="processor.instruct_to_q",
            add_k_proj=processor.instruct_to_k,
            add_k_proj_rname="processor.instruct_to_k",
            add_v_proj=processor.instruct_to_v,
            add_v_proj_rname="processor.instruct_to_v",
            add_o_proj=processor.instruct_out,
            add_o_proj_rname="processor.instruct_out",
            fused_qkv_proj=fused_qkv_proj,
            fused_qkv_proj_rname="processor.img_to_qkv" if fused_qkv_proj is not None else "",
            fused_add_qkv_proj=fused_add_qkv_proj,
            fused_add_qkv_proj_rname="processor.instruct_to_qkv" if fused_add_qkv_proj is not None else "",
            with_rope=True,
            struct_cls=FusedBooguAttentionStruct if fused_qkv_proj is not None else BooguDoubleStreamAttentionStruct,
        )


model_plugin_registry.register(BooguPlugin)


def _boogu_block_types() -> tuple[type | None, type | None]:
    BooguPlugin._ensure_importable()
    try:
        from boogu.models.transformers.transformer_boogu import (
            BooguImageDoubleStreamTransformerBlock,
            BooguImageTransformerBlock,
        )
    except ImportError:
        return None, None
    return BooguImageDoubleStreamTransformerBlock, BooguImageTransformerBlock
