#!/usr/bin/env bash
# Serve the customer model next to the agent: customer_server.sh start MODEL REVISION GPU_SHARE | stop
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$OUT"
PIDFILE=$OUT/customer-server.pid
stop() {
  [ -f "$PIDFILE" ] || return 0
  local pid; pid=$(cat "$PIDFILE")
  kill -TERM -- "-$pid" 2>/dev/null || true # the whole process group, engine included
  for _ in $(seq 30); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$pid" 2>/dev/null || true
  rm -f "$PIDFILE"
  sleep 5 # the driver frees the memory a moment later
}
case "${1:?start or stop}" in
  stop) stop ;;
  start)
    stop
    model=$2 revision=$3 share=$4
    if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
      say "port $PORT is in use by another program: set PORT"; exit 1
    fi
    extra=()
    [[ $model == Qwen/Qwen3.5-* ]] && extra+=(--language-model-only)
    log=$OUT/customer-server-$(basename "$model").log
    say "serve $model on $share of the GPU"
    setsid "$(dirname "$PY")/vllm" serve "$model" --revision "$revision" --host 127.0.0.1 \
      --port "$PORT" --gpu-memory-utilization "$share" --max-model-len "${CUSTOMER_LEN:-8192}" \
      --max-num-seqs "${CUSTOMER_SEQS:-64}" --seed 0 ${DTYPE:+--dtype "$DTYPE"} \
      "${extra[@]}" >"$log" 2>&1 </dev/null &
    pid=$!
    echo "$pid" >"$PIDFILE"
    for _ in $(seq "${START_WAIT:-240}"); do # 20 minutes, the first start downloads the model
      # The model's own name must be in the answer, so that no other server passes for it.
      curl -fsS "$CUSTOMER_URL/models" 2>/dev/null | grep -F "\"$model\"" >/dev/null &&
        { say "ready"; exit 0; }
      kill -0 "$pid" 2>/dev/null || { say "the server died:"; why "$log"; stop; exit 1; }
      sleep 5
    done
    say "the server did not start in time"; why "$log"; stop; exit 1
    ;;
  *) echo "start or stop" >&2; exit 2 ;;
esac
