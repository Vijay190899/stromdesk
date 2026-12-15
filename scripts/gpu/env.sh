# Shared settings of the rented-GPU scripts (docs/RENTED_GPU.md). Sourced, not run.
# Everything lives under $WORK. On a RunPod volume that is /workspace: it survives a stop.
export WORK=${WORK:-/workspace}
export REPO=${REPO:-$WORK/stromdesk}
export HF_HOME=${HF_HOME:-$WORK/hf}
export PY=${PY:-$WORK/venvs/vllm/bin/python}
export OUT=${OUT:-$WORK/results}
export ADAPTERS=${ADAPTERS:-$WORK/adapters} # one directory per adapter, copied in by hand
export MODELS=${MODELS:-$WORK/models}
export PORT=${PORT:-8001}
export CUSTOMER_URL=http://127.0.0.1:$PORT/v1
say() { echo "$(date -u +%H:%M:%S) $*"; }
