#!/usr/bin/env bash
# One evaluation on the rented GPU, run so that it cannot leave anything behind (FAIL-002, FAIL-003).
#
#   bash scripts/gpu/eval_job.sh NAME MINUTES [run_eval.py arguments without --out]
#
# - Writes $OUT/NAME.json and $OUT/NAME.log; a finished result is not run again.
# - Runs in its own process group, so that stopping it also stops vLLM's engine process.
# - Stops itself after MINUTES. A queue never has to kill a run from outside.
# - Starts only on an empty GPU when GPU_ALONE=1 (default 0: several jobs may share it).
# - Success means a result file. The exit status of a pipeline or an echo is not trusted.
set -uo pipefail
source "$(dirname "$0")/env.sh"
name=$1 minutes=$2
shift 2
file=$OUT/$name
mkdir -p "$(dirname "$file")"
if [ -s "$file.json" ]; then say "$name already done"; exit 0; fi
if [ "${GPU_ALONE:-0}" = 1 ] && [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  say "$name FAILED: the GPU is not empty"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  exit 1
fi
cd "$REPO" || exit 1
setsid "$PY" scripts/eval/run_eval.py "$@" --out "$file.json" >"$file.log" 2>&1 </dev/null &
pid=$!
deadline=$((SECONDS + minutes * 60))
while kill -0 "$pid" 2>/dev/null; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    say "$name: time limit of $minutes minutes reached, stopping"
    kill -TERM -- "-$pid" 2>/dev/null
    for _ in $(seq 30); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$pid" 2>/dev/null
    break
  fi
  sleep 5
done
wait "$pid" 2>/dev/null
if [ -s "$file.json" ]; then
  say "$name ok"
else
  say "$name FAILED"
  why "$file.log"
  exit 1
fi
