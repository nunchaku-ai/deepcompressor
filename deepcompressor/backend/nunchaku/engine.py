"""Model-agnostic DeepCompressor to Nunchaku conversion engine."""

import argparse
import fnmatch
import os

import safetensors.torch
import torch
import tqdm

from deepcompressor.backend.nunchaku.specs import (
    LEGACY_KEYS,
    BlockVariantSpec,
    ModelExportSpec,
    OutputPolicy,
)
from deepcompressor.backend.nunchaku.utils import (
    convert_to_nunchaku_w4x4y16_linear_weight,
    convert_to_nunchaku_w4x16_linear_weight,
)


def convert_to_nunchaku_w4x4y16_linear_state_dict(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    smooth: torch.Tensor | None = None,
    lora: tuple[torch.Tensor, torch.Tensor] | None = None,
    shift: torch.Tensor | None = None,
    smooth_fused: bool = False,
    float_point: bool = False,
    subscale: torch.Tensor | None = None,
    output_policy: OutputPolicy = LEGACY_KEYS,
) -> dict[str, torch.Tensor]:
    if weight.ndim > 2:  # pointwise conv
        assert weight.numel() == weight.shape[0] * weight.shape[1]
        weight = weight.view(weight.shape[0], weight.shape[1])
    if scale.numel() > 1:
        assert scale.ndim == weight.ndim * 2
        assert scale.numel() == scale.shape[0] * scale.shape[2]
        scale = scale.view(scale.shape[0], 1, scale.shape[2], 1)
        scale_key = "wcscales" if scale.shape[2] == 1 else "wscales"
    else:
        scale_key = "wtscale"
    if subscale is None:
        subscale_key = ""
    else:
        assert subscale.ndim == weight.ndim * 2
        assert subscale.numel() == subscale.shape[0] * subscale.shape[2]
        assert subscale.numel() > 1
        subscale = subscale.view(subscale.shape[0], 1, subscale.shape[2], 1)
        subscale_key = "wcscales" if subscale.shape[2] == 1 else "wscales"
    emit_bias_key = bias is not None
    if lora is not None and (smooth is not None or shift is not None):
        # unsmooth lora down projection
        dtype = weight.dtype
        lora_down, lora_up = lora
        lora_down = lora_down.to(dtype=torch.float64)
        if smooth is not None and not smooth_fused:
            lora_down = lora_down.div_(smooth.to(torch.float64).unsqueeze(0))
        if shift is not None:
            emit_bias_key = True
            bias = torch.zeros([lora_up.shape[0]], dtype=torch.float64) if bias is None else bias.to(torch.float64)
            if shift.numel() == 1:
                shift = shift.view(1, 1).expand(lora_down.shape[1], 1).to(torch.float64)
            else:
                shift = shift.view(-1, 1).to(torch.float64)
            bias = bias.add_((lora_up.to(dtype=torch.float64) @ lora_down @ shift).view(-1))
            bias = bias.to(dtype=dtype)
        lora = (lora_down.to(dtype=dtype), lora_up)
    weight, scale, bias, smooth, lora, subscale = convert_to_nunchaku_w4x4y16_linear_weight(
        weight, scale=scale, bias=bias, smooth=smooth, lora=lora, float_point=float_point, subscale=subscale
    )
    state_dict: dict[str, torch.Tensor] = {}
    state_dict["qweight"] = weight
    state_dict[scale_key] = scale
    if subscale is not None:
        state_dict[subscale_key] = subscale
    if emit_bias_key:
        state_dict["bias"] = bias
    state_dict[output_policy.smooth_orig_key] = smooth
    state_dict[output_policy.smooth_key] = torch.ones_like(smooth) if smooth_fused else smooth.clone()
    if lora is not None:
        state_dict[output_policy.lora_down_key] = lora[0]
        state_dict[output_policy.lora_up_key] = lora[1]
    return state_dict


def convert_to_nunchaku_w4x16_adanorm_single_state_dict(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
) -> dict[str, torch.Tensor]:
    weight, scale, zero, bias = convert_to_nunchaku_w4x16_linear_weight(
        weight, scale=scale, bias=bias, adanorm_splits=3
    )
    state_dict: dict[str, torch.Tensor] = {}
    state_dict = {}
    state_dict["qweight"] = weight
    state_dict["wscales"] = scale
    state_dict["wzeros"] = zero
    state_dict["bias"] = bias
    return state_dict


def convert_to_nunchaku_w4x16_adanorm_zero_state_dict(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
) -> dict[str, torch.Tensor]:
    weight, scale, zero, bias = convert_to_nunchaku_w4x16_linear_weight(
        weight, scale=scale, bias=bias, adanorm_splits=6
    )
    state_dict: dict[str, torch.Tensor] = {}
    state_dict = {}
    state_dict["qweight"] = weight
    state_dict["wscales"] = scale
    state_dict["wzeros"] = zero
    state_dict["bias"] = bias
    return state_dict


convert_to_nunchaku_w4x16_adanorm_mod_state_dict = convert_to_nunchaku_w4x16_adanorm_zero_state_dict
"""A modulation carrying a shift, a scale and a gate per half splits the same six ways."""


LAYER_CONVERTERS = {
    "adanorm_single": convert_to_nunchaku_w4x16_adanorm_single_state_dict,
    "adanorm_zero": convert_to_nunchaku_w4x16_adanorm_zero_state_dict,
    "adanorm_mod": convert_to_nunchaku_w4x16_adanorm_mod_state_dict,
    "linear": convert_to_nunchaku_w4x4y16_linear_state_dict,
}


def update_state_dict(
    lhs: dict[str, torch.Tensor], rhs: dict[str, torch.Tensor], prefix: str = ""
) -> dict[str, torch.Tensor]:
    for rkey, value in rhs.items():
        lkey = f"{prefix}.{rkey}" if prefix else rkey
        assert lkey not in lhs, f"Key {lkey} already exists in the state dict."
        lhs[lkey] = value
    return lhs


def _get_block_variant(spec: ModelExportSpec, name: str) -> BlockVariantSpec:
    variants = {variant.name: variant for variant in spec.block_variants}
    try:
        return variants[name]
    except KeyError as error:
        raise KeyError(f"export spec {spec.name!r} has no block variant {name!r}") from error


def _resolve_spec_source(state_dict: dict[str, torch.Tensor], block_name: str, local_name: str) -> str:
    wrapped_name = f"{local_name}.linear"
    if f"{block_name}.{wrapped_name}.weight" in state_dict:
        return wrapped_name
    return local_name


def _block_variant_maps(
    variant: BlockVariantSpec,
    state_dict: dict[str, torch.Tensor],
    block_name: str,
) -> dict[str, dict[str, str | list[str]]]:
    local_name_map: dict[str, str | list[str]] = {}
    smooth_name_map: dict[str, str] = {}
    branch_name_map: dict[str, str] = {}
    convert_map: dict[str, str] = {}
    for layer in variant.layers:
        sources = [_resolve_spec_source(state_dict, block_name, name) for name in layer.source_names]
        local_name_map[layer.output_name] = sources[0] if len(sources) == 1 else sources
        if layer.smooth_name:
            smooth_name_map[layer.output_name] = _resolve_spec_source(
                state_dict, block_name, layer.smooth_name
            )
        if layer.branch_name:
            branch_name_map[layer.output_name] = _resolve_spec_source(
                state_dict, block_name, layer.branch_name
            )
        convert_map[layer.output_name] = layer.converter
    return {
        "local_name_map": local_name_map,
        "smooth_name_map": smooth_name_map,
        "branch_name_map": branch_name_map,
        "convert_map": convert_map,
    }


def convert_to_nunchaku_transformer_block_state_dict(
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    block_name: str,
    local_name_map: dict[str, str | list[str]],
    smooth_name_map: dict[str, str],
    branch_name_map: dict[str, str],
    convert_map: dict[str, str],
    float_point: bool = False,
    output_policy: OutputPolicy = LEGACY_KEYS,
) -> dict[str, torch.Tensor]:
    print(f"Converting block {block_name}...")
    converted: dict[str, torch.Tensor] = {}
    candidates: dict[str, torch.Tensor] = {
        param_name: param for param_name, param in state_dict.items() if param_name.startswith(block_name)
    }
    for converted_local_name, candidate_local_names in tqdm.tqdm(
        local_name_map.items(), desc=f"Converting {block_name}", dynamic_ncols=True
    ):
        if isinstance(candidate_local_names, str):
            candidate_local_names = [candidate_local_names]
        candidate_names = [f"{block_name}.{candidate_local_name}" for candidate_local_name in candidate_local_names]
        weight = [candidates[f"{candidate_name}.weight"] for candidate_name in candidate_names]
        bias = [candidates.get(f"{candidate_name}.bias", None) for candidate_name in candidate_names]
        scale = [scale_dict.get(f"{candidate_name}.weight.scale.0", None) for candidate_name in candidate_names]
        subscale = [scale_dict.get(f"{candidate_name}.weight.scale.1", None) for candidate_name in candidate_names]
        if len(weight) > 1:
            bias = None if all(b is None for b in bias) else torch.concat(bias, dim=0)
            if all(s is None for s in scale):
                scale = None
            else:
                if scale[0].numel() == 1:  # switch from per-tensor to per-channel scale
                    assert all(s.numel() == 1 for s in scale)
                    scale = torch.concat(
                        [
                            s.view(-1).expand(weight[i].shape[0]).reshape(weight[i].shape[0], 1, 1, 1)
                            for i, s in enumerate(scale)
                        ],
                        dim=0,
                    )
                else:
                    scale = torch.concat(scale, dim=0)
            subscale = None if all(s is None for s in subscale) else torch.concat(subscale, dim=0)
            weight = torch.concat(weight, dim=0)
        else:
            weight, bias, scale, subscale = weight[0], bias[0], scale[0], subscale[0]
        smooth = smooth_dict.get(f"{block_name}.{smooth_name_map.get(converted_local_name, '')}", None)
        branch = branch_dict.get(f"{block_name}.{branch_name_map.get(converted_local_name, '')}", None)
        if branch is not None:
            branch = (branch["a.weight"], branch["b.weight"])
        if scale is None:
            assert smooth is None and branch is None and subscale is None
            print(f"  - Copying {block_name} weights of {candidate_local_names} as {converted_local_name}.weight")
            converted[f"{converted_local_name}.weight"] = weight.clone().cpu()
            if bias is not None:
                print(f"  - Copying {block_name} biases of {candidate_local_names} as {converted_local_name}.bias")
                converted[f"{converted_local_name}.bias"] = bias.clone().cpu()
            continue
        converter_kind = convert_map[converted_local_name]
        converter = LAYER_CONVERTERS.get(converter_kind)
        if converter is None:
            raise NotImplementedError(f"Conversion of {converter_kind} is not implemented.")
        if converter_kind != "linear":
            print(f"  - Converting {block_name} weights of {candidate_local_names} to {converted_local_name}.")
            update_state_dict(
                converted,
                converter(weight=weight, scale=scale, bias=bias),
                prefix=converted_local_name,
            )
        else:
            smooth_fused = "out_proj" in converted_local_name and smooth_dict.get("proj.fuse_when_possible", True)
            # ShiftedLinear stores the shift beside its nested linear module.
            shift_list = []
            for candidate_name in candidate_names:
                base_name = candidate_name
                shift_val = candidates.get(f"{base_name}.shift", None)
                if shift_val is None:
                    # A spec may name the wrapped linear directly; the shift sits on the wrapper.
                    if base_name.endswith(".linear"):
                        alt_base = base_name[:-7]  # Remove ".linear"
                        shift_val = candidates.get(f"{alt_base}.shift", None)
                shift_list.append(shift_val)
            assert all(s == shift_list[0] for s in shift_list), f"Inconsistent shift values: {shift_list}"
            shift = shift_list[0]
            print(
                f"  - Converting {block_name} weights of {candidate_local_names} to {converted_local_name}."
                f" (smooth_fused={smooth_fused}, shifted={shift is not None}, float_point={float_point})"
            )
            update_state_dict(
                converted,
                converter(
                    weight=weight,
                    scale=scale,
                    bias=bias,
                    smooth=smooth,
                    lora=branch,
                    shift=shift,
                    smooth_fused=smooth_fused,
                    float_point=float_point,
                    subscale=subscale,
                    output_policy=output_policy,
                ),
                prefix=converted_local_name,
            )
    return converted


def _variant_matches(
    variant: BlockVariantSpec,
    state_dict: dict[str, torch.Tensor],
    block_name: str,
) -> bool:
    if not fnmatch.fnmatchcase(block_name, variant.path_pattern):
        return False
    return all(
        f"{block_name}.{_resolve_spec_source(state_dict, block_name, local_name)}.weight" in state_dict
        for local_name in variant.match_all
    )


def _select_block_variant(
    spec: ModelExportSpec,
    state_dict: dict[str, torch.Tensor],
    block_name: str,
) -> BlockVariantSpec:
    candidates = [
        variant for variant in spec.block_variants if _variant_matches(variant, state_dict, block_name)
    ]
    specific = [variant for variant in candidates if variant.match_all]
    selected = specific or candidates
    if len(selected) != 1:
        names = ", ".join(variant.name for variant in selected) or "none"
        raise ValueError(f"expected one {spec.name} variant for {block_name}, found: {names}")
    return selected[0]


def _collect_block_names(spec: ModelExportSpec, state_dict: dict[str, torch.Tensor]) -> list[str]:
    names: set[str] = set()
    for param_name in state_dict:
        for variant in spec.block_variants:
            prefix = variant.path_pattern.split("*", 1)[0]
            if param_name.startswith(prefix):
                depth = len(variant.path_pattern.split("."))
                names.add(".".join(param_name.split(".")[:depth]))
    return sorted(names, key=lambda name: tuple(int(part) if part.isdigit() else part for part in name.split(".")))


def _convert_flat_modules(
    spec: ModelExportSpec,
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    *,
    float_point: bool,
    output_policy: OutputPolicy,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    module_names = sorted(
        key.removesuffix(".weight.scale.0")
        for key in scale_dict
        if key.endswith(".weight.scale.0")
    )
    print(f"Converting {len(module_names)} {spec.name} linear modules...")
    converted: dict[str, torch.Tensor] = {}
    converted_parameter_names: set[str] = set()
    for module_name in tqdm.tqdm(module_names, desc=f"Converting {spec.name} linears", dynamic_ncols=True):
        weight_key = f"{module_name}.weight"
        bias_key = f"{module_name}.bias"
        scale_key = f"{weight_key}.scale.0"
        subscale_key = f"{weight_key}.scale.1"
        if weight_key not in state_dict:
            raise KeyError(f"Missing {spec.name} weight {weight_key}")
        if subscale_key not in scale_dict:
            raise KeyError(f"Missing {spec.name} subscale {subscale_key}")
        branch = branch_dict.get(module_name)
        update_state_dict(
            converted,
            convert_to_nunchaku_w4x4y16_linear_state_dict(
                weight=state_dict[weight_key],
                scale=scale_dict[scale_key],
                bias=state_dict.get(bias_key),
                smooth=smooth_dict.get(module_name),
                lora=None if branch is None else (branch["a.weight"], branch["b.weight"]),
                float_point=float_point,
                subscale=scale_dict[subscale_key],
                output_policy=output_policy,
            ),
            prefix=module_name,
        )
        converted_parameter_names.add(weight_key)
        if bias_key in state_dict:
            converted_parameter_names.add(bias_key)
    other = {key: value for key, value in state_dict.items() if key not in converted_parameter_names}
    return converted, other


def convert_to_nunchaku_model_state_dicts(
    spec: ModelExportSpec,
    state_dict: dict[str, torch.Tensor],
    scale_dict: dict[str, torch.Tensor],
    smooth_dict: dict[str, torch.Tensor],
    branch_dict: dict[str, torch.Tensor],
    *,
    float_point: bool = False,
    output_policy: OutputPolicy | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Convert a model using only its declarative export specification."""
    output_policy = spec.output_policy if output_policy is None else output_policy
    if spec.flat_modules:
        return _convert_flat_modules(
            spec,
            state_dict,
            scale_dict,
            smooth_dict,
            branch_dict,
            float_point=float_point,
            output_policy=output_policy,
        )

    block_names = _collect_block_names(spec, state_dict)
    block_parameters = tuple(f"{block_name}." for block_name in block_names)
    other = {
        key: value for key, value in state_dict.items() if not key.startswith(block_parameters)
    }
    print(f"Converting {len(block_names)} {spec.name} transformer blocks...")
    converted: dict[str, torch.Tensor] = {}
    for block_name in block_names:
        variant = _select_block_variant(spec, state_dict, block_name)
        block_converted = {
            local_name: state_dict[f"{block_name}.{local_name}"].clone().cpu()
            for local_name in variant.passthrough
            if f"{block_name}.{local_name}" in state_dict
        }
        update_state_dict(
            block_converted,
            convert_to_nunchaku_transformer_block_state_dict(
                state_dict=state_dict,
                scale_dict=scale_dict,
                smooth_dict=smooth_dict,
                branch_dict=branch_dict,
                block_name=block_name,
                **_block_variant_maps(variant, state_dict, block_name),
                float_point=float_point,
                output_policy=output_policy,
            ),
        )
        update_state_dict(converted, block_converted, prefix=block_name)
    return converted, other


def _claim_strength(spec: ModelExportSpec, normalized_name: str) -> int:
    """How specifically a specification claims a checkpoint name, or zero if it does not."""
    matched = [
        pattern for pattern in spec.model_name_patterns if fnmatch.fnmatchcase(normalized_name, pattern)
    ]
    return max((len(pattern) for pattern in matched), default=0)


def _select_export_spec(model_name: str) -> ModelExportSpec:
    """Find the export specification for a checkpoint, given only the name it was saved under.

    The candidates are whatever the model plugins declare, so a model becomes exportable by
    saying so in its own plugin and the converter keeps no list to be added to.

    A checkpoint directory is named by whoever trained it, so specifications claim names by
    loose pattern and several will often match one name - ``flux2-klein`` is matched by
    FLUX.1's ``*flux*`` as much as by FLUX.2's ``*klein*``. The most specific claim wins,
    which is what makes a family's patterns safe to write without knowing every other
    family's. Equally specific claims are a genuine ambiguity and are reported rather than
    settled by registration order.

    Args:
        model_name: The name the checkpoint was saved under.

    Returns:
        The specification to convert the checkpoint by.

    Raises:
        ValueError: If no model claims the name, or if two claim it equally.
    """
    from deepcompressor.app.diffusion.models import model_plugin_registry

    specs = model_plugin_registry.export_specs()
    normalized = model_name.lower().replace("-", "").replace("_", "")
    claims = {id(spec): (_claim_strength(spec, normalized), spec) for spec in specs}
    strongest = max((strength for strength, _ in claims.values()), default=0)
    if strongest == 0:
        supported = ", ".join(sorted({spec.name for spec in specs}))
        raise ValueError(f"Cannot detect model type from model name {model_name!r}; supported types: {supported}")
    chosen = {spec.name: spec for strength, spec in claims.values() if strength == strongest}
    if len(chosen) > 1:
        contenders = ", ".join(sorted(chosen))
        raise ValueError(f"Model name {model_name!r} is claimed just as specifically by {contenders}")
    return next(iter(chosen.values()))


def _unrenamed_output_policy(spec: ModelExportSpec) -> OutputPolicy:
    if spec.unrenamed_output_policy is None:
        raise ValueError(
            f"{spec.name} checkpoints do not rely on Nunchaku renaming keys on load, "
            "so there is nothing to opt out of"
        )
    return spec.unrenamed_output_policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quant-path", type=str, required=True, help="path to the quantization checkpoint directory."
    )
    parser.add_argument(
        "--output-root", type=str, default="save_model/", help="root to the output checkpoint directory."
    )
    parser.add_argument(
        "--model-name", type=str, required=True, help="name of the model, which selects the export specification."
    )
    parser.add_argument("--float-point", action="store_true", help="use float-point 4-bit quantization.")
    parser.add_argument(
        "--no-loader-smooth-rename",
        "--no-flux2-smooth-compat",
        dest="no_loader_smooth_rename",
        action="store_true",
        help="emit every key under the name Nunchaku reads today, for a Nunchaku that no longer applies "
        "the legacy .smooth -> .smooth_factor rename on load.",
    )
    args = parser.parse_args()
    if not args.output_root:
        args.output_root = args.quant_path
    model_name = args.model_name
    spec = _select_export_spec(model_name)
    print(f"Detected model type: {spec.name}")

    state_dict_path = os.path.join(args.quant_path, "model.pt")
    scale_dict_path = os.path.join(args.quant_path, "scale.pt")
    smooth_dict_path = os.path.join(args.quant_path, "smooth.pt")
    branch_dict_path = os.path.join(args.quant_path, "branch.pt")
    map_location = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    state_dict = torch.load(state_dict_path, map_location=map_location)
    scale_dict = torch.load(scale_dict_path, map_location="cpu")
    smooth_dict = torch.load(smooth_dict_path, map_location=map_location) if os.path.exists(smooth_dict_path) else {}
    branch_dict = torch.load(branch_dict_path, map_location=map_location) if os.path.exists(branch_dict_path) else {}

    converted_state_dict, other_state_dict = convert_to_nunchaku_model_state_dicts(
        spec,
        state_dict=state_dict,
        scale_dict=scale_dict,
        smooth_dict=smooth_dict,
        branch_dict=branch_dict,
        float_point=args.float_point,
        output_policy=_unrenamed_output_policy(spec) if args.no_loader_smooth_rename else None,
    )
    output_dirpath = os.path.join(args.output_root, model_name)
    os.makedirs(output_dirpath, exist_ok=True)
    safetensors.torch.save_file(converted_state_dict, os.path.join(output_dirpath, "transformer_blocks.safetensors"))
    safetensors.torch.save_file(other_state_dict, os.path.join(output_dirpath, "unquantized_layers.safetensors"))
    print(f"Quantized model saved to {output_dirpath}.")
