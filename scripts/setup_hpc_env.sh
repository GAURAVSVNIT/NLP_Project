#!/usr/bin/env bash
# Builds the Python environment that scripts/run.sh expects. Run once on the cluster LOGIN node;
# compute nodes have no internet. These are the commands the environment was built with on
# 2026-11-04; envs/hpc-requirements.txt is the exact freeze of the result.
#   bash scripts/setup_hpc_env.sh
set -euo pipefail
PRAKRIT_HOME="${PRAKRIT_HOME:-$HOME/prakrit_pp}"
export PATH="$HOME/.local/bin:$PATH" UV_HTTP_TIMEOUT=600
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p "$PRAKRIT_HOME/models" && cd "$PRAKRIT_HOME"
[ -d .venv ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0"
uv pip install --python .venv/bin/python "transformers==4.53.2" "peft==0.20.0" "IndicTransToolkit==1.1.1" \
  "sacrebleu==2.6.0" "sentencepiece==0.2.2" "datasets==5.0.1" "accelerate==1.15.0" "evaluate==0.4.6"
.venv/bin/python -c "import torch, transformers, sacrebleu; print(torch.__version__, transformers.__version__, sacrebleu.__version__)"
echo "Base models must sit in $PRAKRIT_HOME/models/<name>, e.g. indictrans2-indic-en-1B (ai4bharat/indictrans2-indic-en-1B)."
