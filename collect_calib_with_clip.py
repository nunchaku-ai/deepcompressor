import os
import subprocess
import sys
import pathlib
import yaml

work_dir = r"D:\nu\deepcompressor-sdxl"

# Visual Studio 2022のvcvars64.batを検索
vs_install_dir = pathlib.Path("C:/Program Files/Microsoft Visual Studio/2022")
vcvars_path = None

for edition in ["Community", "Professional", "Enterprise", "BuildTools"]:
    vcvars = vs_install_dir / edition / "VC/Auxiliary/Build/vcvars64.bat"
    if vcvars.exists():
        vcvars_path = vcvars
        break

if not vcvars_path:
    # vcvars64.batが見つからない場合、親プロセスの環境変数をそのまま使用
    print("Warning: Visual Studio vcvars64.bat not found, using current environment")

# 環境変数を設定
env = os.environ.copy()
env["PYTHONPATH"] = work_dir
env["XFORMERS_DISABLED"] = "1"

# Visual Studioの環境変数を設定するコマンドを構築
if vcvars_path:
    # vcvars64.batを実行して環境変数を設定してから、pythonコマンドを実行
    cmd = f'"{vcvars_path}" && cd /d {work_dir} && python -m deepcompressor.app.diffusion.dataset.collect.calib examples/diffusion/configs/model/sdxl.yaml examples/diffusion/configs/collect/qdiff.yaml'
    result = subprocess.run(cmd, shell=True)
else:
    # vcvars64.batが見つからない場合、通常通り実行
    result = subprocess.run([
        "python",
        "-m", "deepcompressor.app.diffusion.dataset.collect.calib",
        "examples/diffusion/configs/model/sdxl.yaml",
        "examples/diffusion/configs/collect/qdiff.yaml"
    ], cwd=work_dir, env=env)

if result.returncode != 0:
    input("Press Enter to continue...")
    sys.exit(result.returncode)

# キャリブレーション成功後、CLIP抽出を実行
print("\n" + "="*60)
print("Extracting CLIP L and G from model...")
print("="*60 + "\n")

# YAMLファイルからunet_pathを取得
yaml_path = os.path.join(work_dir, "examples/diffusion/configs/model/sdxl.yaml")
with open(yaml_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)
    unet_path = config['pipeline']['unet_path']

# パスを正規化（Windows形式に統一）
unet_path = os.path.normpath(unet_path)

# 出力ファイル名を生成（既存のロジックに従う）
base_name = os.path.splitext(os.path.basename(unet_path))[0]
base_dir = os.path.dirname(unet_path)
output_l = os.path.join(base_dir, f"{base_name}_clip_l.safetensors")
output_g = os.path.join(base_dir, f"{base_name}_clip_g.safetensors")

# extract_sdxl_clips.pyの関数をインポートして実行
sys.path.insert(0, r"D:\nu")
from extract_sdxl_clips import extract_sdxl_clips

extract_sdxl_clips(unet_path, output_l, output_g)

input("Press Enter to continue...")
