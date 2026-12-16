#!/usr/bin/env bash
# Prepare a fresh rented machine: vLLM environment, this package, merged SFT models.
# Run from the cloned repository: bash scripts/gpu/setup.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"
mkdir -p "$OUT" "$MODELS" "$ADAPTERS" "$HF_HOME"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/uv-cache} UV_PYTHON_INSTALL_DIR=$WORK/uv-python UV_LINK_MODE=copy
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
VENV=$(dirname "$(dirname "$PY")")
[ -x "$PY" ] || uv venv --python 3.12 "$VENV"
# The versions of the workstation's vLLM environment (EXP-003).
uv pip install --python "$PY" vllm==0.35.0 torch==2.14.0 transformers==5.25.1
uv pip install --python "$PY" --no-deps -e .
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" - <<'P'
import torch
import vllm

assert torch.cuda.is_available(), "no GPU visible to torch"
print("torch", torch.__version__, "vllm", vllm.__version__, torch.cuda.get_device_name(0))
P
for dir in "$ADAPTERS"/*/; do
  [ -f "$dir/adapter_model.safetensors" ] || continue
  name=$(basename "$dir")
  [ -f "$MODELS/$name/stromdesk_merge.json" ] && { say "have $name"; continue; }
  say "merge $name"
  "$PY" scripts/sft/merge_adapter.py --adapter "$dir" --out "$MODELS/$name" | tail -n 14
done
say "setup done"
