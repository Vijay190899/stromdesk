#!/usr/bin/env bash
# EXP-020: one model on unchanged and changed tasks. shifts.sh NAME MODEL OUT_DIR [GPU_SHARE]
# Finished runs are skipped. PY is the Python of the vLLM environment.
set -uo pipefail
name=$1 model=$2 out=$3 share=${4:-0.8}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p "$out"
run() { # test name, then run_eval arguments
  local file=$out/$name-$1; shift
  [ -s "$file.json" ] && return 0
  "$PY" scripts/eval/run_eval.py --model "$model" --gpu-memory-utilization "$share" "$@" \
    --out "$file.json" >"$file.log" 2>&1
  local code=$?  # saved first: inside the echo, $? would be the status of basename
  [ -s "$file.json" ] || code="$code FAILED, no result"
  echo "$(date -u +%H:%M:%S) $(basename "$file") exit $code"
}
run base --quick
run train --limit 500 --split-part train
run names --quick --shift names
run wording --quick --shift wording
run all --quick --shift names,wording,prices=cents,notice,band
run no-policy --quick --no-policy
run i2 --intents I2 --limit 400
run i2-round --intents I2 --limit 400 --shift prices=round
run i2-cents --intents I2 --limit 400 --shift prices=cents
run i2-band --intents I2 --limit 400 --shift band
run i4 --intents I4 --limit 400
run i4-notice --intents I4 --limit 400 --shift notice
