import os
import subprocess
import sys
import pathlib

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
    cmd = f'"{vcvars_path}" && cd /d {work_dir} && python -m deepcompressor.app.diffusion.ptq examples/diffusion/configs/model/sdxl.yaml examples/diffusion/configs/svdquant/fp4.yaml --skip-eval --skip-gen --export-nunchaku-sdxl "D:\\nu\\r128_svdq_fp4_realvisxlV50_v50Bakedvae.safetensors"'
    result = subprocess.run(cmd, shell=True)
else:
    # vcvars64.batが見つからない場合、通常通り実行
    result = subprocess.run([
        "python",
        "-m", "deepcompressor.app.diffusion.ptq",
        "examples/diffusion/configs/model/sdxl.yaml",
        "examples/diffusion/configs/svdquant/fp4.yaml",
        "--skip-eval", "--skip-gen",
        "--export-nunchaku-sdxl", r"D:\nu\r128_svdq_fp4_realvisxlV50_v50Bakedvae.safetensors"
    ], cwd=work_dir, env=env)

if result.returncode != 0:
    input("Press Enter to continue...")
    sys.exit(result.returncode)

input("Press Enter to continue...")
