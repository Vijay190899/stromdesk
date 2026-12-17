# Shared settings of the rented-GPU scripts (docs/RENTED_GPU.md). Sourced, not run.
# Everything lives under $WORK. On a RunPod volume that is /workspace: it survives a stop.
export WORK=${WORK:-/workspace}
export REPO=${REPO:-$WORK/stromdesk}
export HF_HOME=${HF_HOME:-$WORK/hf}
export PY=${PY:-$WORK/venvs/vllm/bin/python}
export OUT=${OUT:-$WORK/results}
export ADAPTERS=${ADAPTERS:-$WORK/adapters} # one directory per adapter, copied in by hand
export MODELS=${MODELS:-$WORK/models}
export PORT=${PORT:-18001} # RunPod's PyTorch template has a web server of its own on 8001
export CUSTOMER_URL=http://127.0.0.1:$PORT/v1
# An SSH session does not have the Pod's variables. Without them nothing could stop the machine.
[ -n "${RUNPOD_POD_ID:-}" ] || ! [ -r /etc/rp_environment ] ||
  eval "$(grep -E '^export RUNPOD_(POD_ID|API_KEY)=' /etc/rp_environment)"
say() { echo "$(date -u +%H:%M:%S) $*"; }
why() { # the cause is far above the end of a vLLM log
  grep -E '(Error|Exception): ' "$1" | awk '!seen[$0]++' | cut -c1-500 | tail -n 6
  echo "full log: $1"
}
