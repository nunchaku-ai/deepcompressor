
import os
import json
import torch
from safetensors.torch import load_file, save_file

def merge_models():
    merge_dir = r"d:\nu\merge"
    base_dir = r"d:\nu"
    
    # mergeディレクトリ内の.safetensorsファイルを検索
    files = [f for f in os.listdir(merge_dir) if f.endswith(".safetensors")]
    
    # ファイルを分類
    unet_path = None
    clip_l_path = None
    clip_g_path = None
    
    for f in files:
        if f.endswith("_clip_l.safetensors"):
            clip_l_path = os.path.join(merge_dir, f)
        elif f.endswith("_clip_g.safetensors"):
            clip_g_path = os.path.join(merge_dir, f)
        elif "_clip_" not in f:
            # CLIPファイルではない = UNetファイル
            unet_path = os.path.join(merge_dir, f)
    
    # ファイルの検出確認
    if not unet_path:
        print("Error: UNet file not found in merge directory")
        return
    if not clip_l_path:
        print("Error: CLIP-L file not found in merge directory")
        return
    if not clip_g_path:
        print("Error: CLIP-G file not found in merge directory")
        return
    
    print(f"Found UNet: {os.path.basename(unet_path)}")
    print(f"Found CLIP-L: {os.path.basename(clip_l_path)}")
    print(f"Found CLIP-G: {os.path.basename(clip_g_path)}")
    
    # 出力ファイル名を生成（UNetファイル名から_integrated.safetensorsに変更）
    unet_basename = os.path.basename(unet_path)
    output_basename = os.path.splitext(unet_basename)[0] + "_integrated.safetensors"
    output_path = os.path.join(base_dir, output_basename)
    
    print(f"Output will be saved to: {output_path}\n")

    print(f"Loading UNet from {unet_path}...")
    # Load UNet with full metadata
    # safetensors.torch.load_file doesn't return metadata by default? 
    # Actually checking the definition, it doesn't. We need to use safe_open to get metadata.
    from safetensors import safe_open

    unet_sd = {}
    unet_metadata = {}
    
    with safe_open(unet_path, framework="pt", device="cpu") as f:
        unet_metadata = f.metadata()
        for k in f.keys():
            unet_sd[k] = f.get_tensor(k)
            
    print(f"UNet metadata found: {unet_metadata.keys()}")

    combined_sd = {}

    # 1. Process UNet (prefix with model.diffusion_model.)
    print("Processing UNet keys...")
    for k, v in unet_sd.items():
        new_key = f"model.diffusion_model.{k}"
        combined_sd[new_key] = v

    # 2. Process CLIP-L
    # Source: text_model.text_model.embeddings... (sometimes) or text_model.embeddings...
    # Target: conditioner.embedders.0.transformer.text_model.embeddings...
    print(f"Loading CLIP-L from {clip_l_path}...")
    clip_l_sd = load_file(clip_l_path)
    for k, v in clip_l_sd.items():
        # Clean key: ensure we have exactly one "text_model." at the start relative to the transformer root
        # ComfyUI expects: conditioner.embedders.0.transformer.text_model.embeddings...
        # If source is "text_model.text_model.embeddings...", we strip one.
        clean_k = k
        if clean_k.startswith("text_model.text_model."):
            clean_k = clean_k[len("text_model."):]
        
        # We assume clean_k is now "text_model.embeddings..." or "text_model.encoder..."
        new_key = f"conditioner.embedders.0.transformer.{clean_k}"
        combined_sd[new_key] = v.contiguous()

    # 3. Process CLIP-G
    # Source: OpenCLIP format (model.transformer.resblocks... or model.token_embedding...)
    # Target: conditioner.embedders.1.model.transformer.resblocks...
    # ComfyUI's internal conversion will handle OpenCLIP -> HF mapping (including QKV splitting)
    # as long as the keys are mapped to `clip_g.*`. 
    # Comfy maps `conditioner.embedders.1.model.` -> `clip_g.`.
    # So we just need to place OpenCLIP keys under `conditioner.embedders.1.model.`.
    print(f"Loading CLIP-G from {clip_g_path}...")
    clip_g_sd = load_file(clip_g_path)
    
    for k, v in clip_g_sd.items():
        # Strip "model." prefix from OpenCLIP keys if present
        clean_k = k
        if clean_k.startswith("model."):
            clean_k = clean_k[6:]
            
        # Place directly under conditioner.embedders.1.model.
        new_key = f"conditioner.embedders.1.model.{clean_k}"
        combined_sd[new_key] = v.contiguous()


    # 4. Save
    print(f"Saving merged model to {output_path}...")
    # Clean None values from metadata just in case
    if unet_metadata:
        unet_metadata = {k: v for k, v in unet_metadata.items() if v is not None}
    
    save_file(combined_sd, output_path, metadata=unet_metadata)
    print("Done!")

if __name__ == "__main__":
    merge_models()
