#!/usr/bin/env bash
# Fixed entry point for every experiment node (the project's run command is `bash scripts/run.sh`).
# What runs is decided by configs/experiment.json on the node's branch, never by this file.
#
# The cluster's compute nodes have no internet, so the Python environment and the base models
# are prepared once on the login node (scripts/setup_hpc_env.sh) and found through these paths:
#   PRAKRIT_HOME    default $HOME/prakrit_pp
#   PRAKRIT_PYTHON  default $PRAKRIT_HOME/.venv/bin/python
#   PRAKRIT_MODELS  default $PRAKRIT_HOME/models      (base model folders)
#   PRAKRIT_OUT     default $PRAKRIT_HOME/orx_out     (hypotheses and metrics per run)
set -euo pipefail
cd "$(dirname "$0")/.."

PRAKRIT_HOME="${PRAKRIT_HOME:-$HOME/prakrit_pp}"
PY="${PRAKRIT_PYTHON:-$PRAKRIT_HOME/.venv/bin/python}"
export PRAKRIT_MODELS="${PRAKRIT_MODELS:-$PRAKRIT_HOME/models}"
export PRAKRIT_OUT="${PRAKRIT_OUT:-$PRAKRIT_HOME/orx_out}"
# models/ (and data_ext/ beside it) are links from $PRAKRIT_HOME into the login node's /data.
# The compute nodes see that disk one level down (autofs: /data -> /nfsroot/data, whose key
# `data` mounts server:/data), so a link that resolves on the login node dangles here.
if [ ! -e "$PRAKRIT_MODELS/" ] && [ -L "$PRAKRIT_MODELS" ]; then
  t="$(readlink "$PRAKRIT_MODELS")"
  case "$t" in /data/*) [ -d "/data/data${t#/data}" ] && PRAKRIT_MODELS="/data/data${t#/data}" ;; esac
  echo "models link does not resolve on this node; using $PRAKRIT_MODELS"
fi
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
# The cluster cancels a job whose GPU memory stays above its shard allowance. Expandable segments
# keep the memory PyTorch holds close to the memory it actually uses. PyTorch's own caching
# allocator asserts that NVML starts, so a node whose NVML is broken (driver/library mismatch
# after a driver update) gets CUDA's stream-ordered allocator instead: same numbers.
if nvidia-smi -L 2>/dev/null; then
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
else
  echo "nvidia-smi not available: NVML unusable on this node, using backend:cudaMallocAsync"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-backend:cudaMallocAsync}"
fi

if [ ! -x "$PY" ]; then
  echo "Python environment not found at $PY. Build it on the login node: bash scripts/setup_hpc_env.sh" >&2
  exit 2
fi
echo "host=$(hostname) start=$(date -Is) commit=${ORX_COMMIT:-unknown} run=${ORX_RUN_ID:-none}"
exec "$PY" -u src/train_eval_cv.py --config configs/experiment.json
