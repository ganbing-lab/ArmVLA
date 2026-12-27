#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py="$PWD/output/linux-venv/bin/python"
[[ -x "$py" ]] || { echo 'Run bash train/xvla/setup.sh first' >&2; exit 1; }
export HF_HOME="$PWD/output/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "$py" -u -m train.xvla.fit "$@"
