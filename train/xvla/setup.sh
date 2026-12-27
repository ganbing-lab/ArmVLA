#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v uv >/dev/null || { echo 'Install uv first: python3 -m pip install --user uv' >&2; exit 1; }
export UV_CACHE_DIR="$PWD/output/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/output/python"
export HF_HOME="$PWD/output/hf"
venv="$PWD/output/linux-venv"
py="$venv/bin/python"
if [[ ! -x "$py" ]]; then uv venv --python 3.13 "$venv"; fi
uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128 torchvision==0.24.1+cu128
uv pip install --python "$py" -r train/xvla/requirements.txt
uv pip check --python "$py"
"$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required"; print(torch.__version__, torch.cuda.get_device_name())'
if [[ ! -d output/xvla-base || -f output/xvla-base/.downloading ]]; then
    mkdir -p output/xvla-base
    touch output/xvla-base/.downloading
    "$venv/bin/hf" download lerobot/xvla-base config.json model.safetensors policy_preprocessor.json \
        --revision cdb7964e4fe842935d671bfab5a5ebe00a96648c --local-dir output/xvla-base
    rm output/xvla-base/.downloading
fi
if [[ ! -d output/bart-large || -f output/bart-large/.downloading ]]; then
    mkdir -p output/bart-large
    touch output/bart-large/.downloading
    "$venv/bin/hf" download facebook/bart-large config.json tokenizer_config.json tokenizer.json vocab.json merges.txt \
        --revision cb48c1365bd826bd521f650dc2e0940aee54720c --local-dir output/bart-large
    rm output/bart-large/.downloading
fi
echo 'f05bc0fab1c9523d7f5d6b41a651313641ca2227a88822249845da8e20e036c9  output/xvla-base/model.safetensors' | sha256sum -c -
bash train/xvla/run.sh check "$@"
