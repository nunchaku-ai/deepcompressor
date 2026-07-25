import torch.nn as nn
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_flux import FluxAttention, FluxSingleTransformerBlock

try:
    from diffusers.models.transformers.transformer_flux2 import (
        Flux2Attention,
        Flux2FeedForward,
        Flux2ParallelSelfAttention,
        Flux2SingleTransformerBlock,
        Flux2TransformerBlock,
    )
except ImportError:
    Flux2Attention = None
    Flux2FeedForward = None
    Flux2ParallelSelfAttention = None
    Flux2SingleTransformerBlock = None
    Flux2TransformerBlock = None

try:
    from diffusers.models.transformers.transformer_wan import WanAttention
except ImportError:
    WanAttention = None

from deepcompressor.nn.patch.conv import ConcatConv2d, ShiftedConv2d
from deepcompressor.nn.patch.linear import (
    ConcatLinear,
    FusedQKVLinear,
    FusedSwiGLUFeedForward,
    ShiftedLinear,
    SplitOutputLinear,
)
from deepcompressor.utils import patch, tools

from .attention import DiffusionAttentionProcessor
from .struct import DiffusionFeedForwardStruct, DiffusionModelStruct, DiffusionResnetStruct, UNetStruct

__all__ = [
    "replace_up_block_conv_with_concat_conv",
    "replace_fused_linear_with_concat_linear",
    "replace_boogu_feed_forward_with_fused_linear",
    "replace_boogu_attention_with_fused_qkv",
    "remove_boogu_unfused_qkv",
    "replace_attn_processor",
    "shift_boogu_silu_linear_inputs",
    "shift_input_activations",
]

try:
    from boogu.models.transformers.block_lumina2 import (
        LuminaFeedForward,
        LuminaLayerNormContinuous,
        LuminaRMSNormZero,
    )
except ImportError:
    LuminaFeedForward = None
    LuminaLayerNormContinuous = None
    LuminaRMSNormZero = None


def shift_boogu_silu_linear_inputs(model: nn.Module) -> None:
    """Shift inputs of Boogu modulation Linears that directly follow SiLU."""
    if LuminaRMSNormZero is None or LuminaLayerNormContinuous is None:
        return
    logger = tools.logging.getLogger(__name__)
    replacements: list[tuple[str, nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, LuminaRMSNormZero) and isinstance(module.linear, nn.Linear):
            replacements.append((name, module, "linear", module.linear))
        elif isinstance(module, LuminaLayerNormContinuous) and isinstance(module.linear_1, nn.Linear):
            replacements.append((name, module, "linear_1", module.linear_1))
    logger.info("Shifting SiLU inputs for %d Boogu modulation Linears.", len(replacements))
    for name, parent, field_name, linear in replacements:
        shifted = ShiftedLinear.from_linear(linear, shift=0.2734375)
        shifted.linear.unsigned = True
        setattr(parent, field_name, shifted)
        logger.debug("- Shifted %s.%s by 0.2734375", name, field_name)


def replace_boogu_feed_forward_with_fused_linear(model: nn.Module) -> None:
    """Fuse Boogu LuminaFeedForward's two SwiGLU input projections."""
    if LuminaFeedForward is None:
        return
    logger = tools.logging.getLogger(__name__)
    parents_map = patch.get_module_parents_map(model)
    replacements = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LuminaFeedForward) and not isinstance(module, FusedSwiGLUFeedForward)
    ]
    logger.info("Fusing Boogu feed-forward input projections in %d modules.", len(replacements))
    for name, module in replacements:
        fused = FusedSwiGLUFeedForward(
            module.linear_1,
            module.linear_2,
            module.linear_3,
            module.swiglu,
        )
        fused.linear_1.is_fused_swiglu_fc1 = True
        for _, parent_module, child_name in parents_map[module]:
            setattr(parent_module, child_name, fused)
        logger.debug("- Fused %s.linear_1 and %s.linear_3", name, name)


def replace_boogu_attention_with_fused_qkv(model: nn.Module) -> None:
    """Fuse Boogu GQA projections which consume the same hidden states."""
    logger = tools.logging.getLogger(__name__)
    num_self, num_double = 0, 0
    for module in model.modules():
        processor = getattr(module, "processor", None)
        if processor is None or not processor.__class__.__name__.startswith("BooguImage"):
            continue
        if all(hasattr(module, name) for name in ("to_q", "to_k", "to_v")) and not hasattr(module, "to_qkv"):
            module.to_qkv = FusedQKVLinear.from_linears([module.to_q, module.to_k, module.to_v])
            num_self += 1
        if all(hasattr(processor, name) for name in ("img_to_q", "img_to_k", "img_to_v")):
            if not hasattr(processor, "img_to_qkv"):
                processor.img_to_qkv = FusedQKVLinear.from_linears(
                    [processor.img_to_q, processor.img_to_k, processor.img_to_v]
                )
                processor.instruct_to_qkv = FusedQKVLinear.from_linears(
                    [processor.instruct_to_q, processor.instruct_to_k, processor.instruct_to_v]
                )
                num_double += 1
    logger.info("Fused Boogu GQA projections in %d self-attentions and %d double-stream attentions.", num_self, num_double)


def remove_boogu_unfused_qkv(model: nn.Module) -> None:
    """Drop source Q/K/V parameters after the fused model struct has been constructed."""
    for module in model.modules():
        processor = getattr(module, "processor", None)
        if hasattr(module, "to_qkv"):
            for name in ("to_q", "to_k", "to_v"):
                if hasattr(module, name):
                    delattr(module, name)
        if processor is not None and hasattr(processor, "img_to_qkv"):
            for prefix in ("img", "instruct"):
                for suffix in ("q", "k", "v"):
                    name = f"{prefix}_to_{suffix}"
                    if hasattr(processor, name):
                        delattr(processor, name)


def replace_up_block_conv_with_concat_conv(model: nn.Module) -> None:
    """Replace up_block convolutions in UNet with ConcatConv."""
    model_struct = DiffusionModelStruct.construct(model)
    if not isinstance(model_struct, UNetStruct):
        return
    logger = tools.logging.getLogger(__name__)
    logger.info("Replacing up_block convolutions with ConcatConv.")
    tools.logging.Formatter.indent_inc()
    parents_map = patch.get_module_parents_map(model)
    for up_block in model_struct.up_block_structs:
        logger.info(f"+ Replacing convolutions in up_block {up_block.name}")
        tools.logging.Formatter.indent_inc()
        for resnet in up_block.resnet_structs:
            assert len(resnet.convs[0]) == 1
            conv, conv_name = resnet.convs[0][0], resnet.conv_names[0][0]
            logger.info(f"- Replacing {conv_name} in resnet {resnet.name}")
            tools.logging.Formatter.indent_inc()
            if resnet.idx == 0:
                if up_block.idx == 0:
                    prev_block = model_struct.mid_block_struct
                else:
                    prev_block = model_struct.up_block_structs[up_block.idx - 1]
                logger.info(f"+ using previous block {prev_block.name}")
                prev_channels = prev_block.resnet_structs[-1].convs[-1][-1].out_channels
            else:
                prev_channels = up_block.resnet_structs[resnet.idx - 1].convs[-1][-1].out_channels
            logger.info(f"+ conv_in_channels = {prev_channels}/{conv.in_channels}")
            logger.info(f"+ conv_out_channels = {conv.out_channels}")
            concat_conv = ConcatConv2d.from_conv2d(conv, [prev_channels])
            for parent_name, parent_module, child_name in parents_map[conv]:
                logger.info(f"+ replacing {child_name} in {parent_name}")
                setattr(parent_module, child_name, concat_conv)
            tools.logging.Formatter.indent_dec()
        tools.logging.Formatter.indent_dec()
    tools.logging.Formatter.indent_dec()


def replace_fused_linear_with_concat_linear(model: nn.Module) -> None:
    """Replace fused Linear in FluxSingleTransformerBlock / Flux2 blocks with ConcatLinear."""
    logger = tools.logging.getLogger(__name__)
    logger.info("Replacing fused Linear with ConcatLinear.")
    tools.logging.Formatter.indent_inc()
    for name, module in model.named_modules():
        if isinstance(module, FluxSingleTransformerBlock):
            logger.info(f"+ Replacing fused Linear in {name} with ConcatLinear.")
            tools.logging.Formatter.indent_inc()
            logger.info(f"- in_features = {module.proj_out.out_features}/{module.proj_out.in_features}")
            logger.info(f"- out_features = {module.proj_out.out_features}")
            tools.logging.Formatter.indent_dec()
            module.proj_out = ConcatLinear.from_linear(module.proj_out, [module.proj_out.out_features])
        elif Flux2ParallelSelfAttention is not None and isinstance(module, Flux2ParallelSelfAttention):
            inner_dim = module.inner_dim
            fused = module.to_qkv_mlp_proj
            total_out = fused.out_features
            mlp_gate_up = total_out - 3 * inner_dim
            logger.info(f"+ Splitting fused to_qkv_mlp_proj in {name} (inner={inner_dim}, mlp_gate_up={mlp_gate_up}).")
            module.to_qkv_mlp_proj = SplitOutputLinear.from_linear(
                fused, [inner_dim, inner_dim, inner_dim, mlp_gate_up]
            )
            logger.info(f"+ Splitting fused to_out in {name} ({module.to_out.in_features} -> {module.to_out.out_features}).")
            module.to_out = ConcatLinear.from_linear(module.to_out, [inner_dim])
    tools.logging.Formatter.indent_dec()


def shift_input_activations(model: nn.Module) -> None:
    """Shift input activations of convolutions and linear layers if their lowerbound is negative.

    Args:
        model (nn.Module): model to shift input activations.
    """
    logger = tools.logging.getLogger(__name__)
    model_struct = DiffusionModelStruct.construct(model)
    module_parents_map = patch.get_module_parents_map(model)
    logger.info("- Shifting input activations.")
    tools.logging.Formatter.indent_inc()
    for _, module_name, module, parent, field_name in model_struct.named_key_modules():
        lowerbound = None
        if isinstance(parent, DiffusionResnetStruct) and field_name.startswith("conv"):
            lowerbound = parent.config.intermediate_lowerbound
        elif isinstance(parent, DiffusionFeedForwardStruct) and field_name.startswith("down_proj"):
            lowerbound = parent.config.intermediate_lowerbound
        if lowerbound is not None and lowerbound < 0:
            shift = -lowerbound
            logger.info(f"+ Shifting input activations of {module_name} by {shift}")
            tools.logging.Formatter.indent_inc()
            if isinstance(module, nn.Linear):
                shifted = ShiftedLinear.from_linear(module, shift=shift)
                shifted.linear.unsigned = True
            elif isinstance(module, nn.Conv2d):
                shifted = ShiftedConv2d.from_conv2d(module, shift=shift)
                shifted.conv.unsigned = True
            else:
                raise NotImplementedError(f"Unsupported module type {type(module)}")
            for parent_name, parent_module, child_name in module_parents_map[module]:
                logger.info(f"+ Replacing {child_name} in {parent_name}")
                setattr(parent_module, child_name, shifted)
            tools.logging.Formatter.indent_dec()
    tools.logging.Formatter.indent_dec()


def replace_attn_processor(model: nn.Module) -> None:
    """Replace Attention processor with DiffusionAttentionProcessor."""
    logger = tools.logging.getLogger(__name__)
    logger.info("Replacing Attention processors.")
    tools.logging.Formatter.indent_inc()
    attn_types = (Attention, FluxAttention)
    if Flux2Attention is not None:
        attn_types = attn_types + (Flux2Attention,)
    if WanAttention is not None:
        attn_types = attn_types + (WanAttention,)
    for name, module in model.named_modules():
        if isinstance(module, attn_types):
            logger.info(f"+ Replacing {name} processor with DiffusionAttentionProcessor.")
            module.set_processor(DiffusionAttentionProcessor(module.processor))
    tools.logging.Formatter.indent_dec()
