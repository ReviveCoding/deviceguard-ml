#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/bin:$PATH"

export DEVICEGUARD_REPO="/mnt/c/Users/bjw-0/Downloads/deviceguard-ml"
export DEVICEGUARD_RUNTIME_ROOT="/home/bjw-0/.local/share/deviceguard-ml-runtime"
export DEVICEGUARD_DATA_ROOT="/home/bjw-0/.local/share/deviceguard-ml-runtime/data"
export DEVICEGUARD_ENV_ROOT="/home/bjw-0/.local/share/deviceguard-ml-runtime/envs"
export DEVICEGUARD_MODEL_CACHE="/home/bjw-0/.local/share/deviceguard-ml-runtime/models"

export XDG_CACHE_HOME="/home/bjw-0/.local/share/deviceguard-ml-runtime/cache"
export UV_CACHE_DIR="/home/bjw-0/.local/share/deviceguard-ml-runtime/cache/uv"
export PIP_CACHE_DIR="/home/bjw-0/.local/share/deviceguard-ml-runtime/cache/pip"
export HF_HOME="/home/bjw-0/.local/share/deviceguard-ml-runtime/cache/huggingface"
export TORCH_HOME="/home/bjw-0/.local/share/deviceguard-ml-runtime/cache/torch"
export TMPDIR="/home/bjw-0/.local/share/deviceguard-ml-runtime/tmp"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DEVICEGUARD_GPU_REQUIRED=1
export DEVICEGUARD_GPU_COUNT=1
export DEVICEGUARD_MAX_GPU_JOBS=1
export DEVICEGUARD_MAX_HEAVY_GPU_JOBS_PER_GPU=1
export DEVICEGUARD_CPU_WORKERS=24

export PYTHONUNBUFFERED=1

cd "/mnt/c/Users/bjw-0/Downloads/deviceguard-ml"

exec codex \
  --approve-for-me \
  -C "/mnt/c/Users/bjw-0/Downloads/deviceguard-ml" \
  --add-dir "/home/bjw-0/.local/share/deviceguard-ml-runtime" \
  -c 'sandbox_workspace_write.network_access=true' \
  -c 'web_search="live"' \
  -c 'model_reasoning_effort="high"'