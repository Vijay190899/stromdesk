#!/usr/bin/env bash
# EXP-018 on one rented GPU: choose a customer model, then evaluate the agents with it.
#
#   bash scripts/gpu/model_customer.sh        # everything, then stop the machine
#   KEEP_RUNNING=1 bash scripts/gpu/model_customer.sh
#
# Finished steps are skipped, so the script can be started again after an interruption.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
cd "$REPO" || exit 1
mkdir -p "$OUT"
# name | model | revision | share of the GPU. In order of size: the first accepted one is used.
CANDIDATES=${CANDIDATES:-"
qwen3.5-9b|Qwen/Qwen3.5-9B|c202236235762e1c871ad0ccb60c8ee5ba337b9a|0.62
qwen3.5-35b-a3b-int4|Qwen/Qwen3.5-35B-A3B-GPTQ-Int4|3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b|0.70
qwen3.5-27b-fp8|Qwen/Qwen3.5-27B-FP8|97f5941bf617e31c5e237364a8602ce3f03a551a|0.78
"}
# name=model@simulator seed. Each training run meets another seed of the customer, so the spread
# between the runs of one data set covers both. Runs with the same seed are compared as pairs.
AGENTS=${AGENTS:-"demo-v3-s0=$MODELS/demo-v3-s0@0 demo-v2=$MODELS/demo-v2@0 zero-shot=Qwen/Qwen3.5-2B@0
demo-v3-s1=$MODELS/demo-v3-s1@1 demo-v2-s1=$MODELS/demo-v2-s1@1 demo-v3-s2=$MODELS/demo-v3-s2@2"}
AGENT_SHARE=${AGENT_SHARE:-0.17}
CHECK_ARGS=${CHECK_ARGS:-"--start 100 --tasks 200"}
EVAL_ARGS=${EVAL_ARGS:-"--split dev"}
PARITY_ARGS=${PARITY_ARGS:-"--split dev --quick"}

finish() {
  bash "$HERE/customer_server.sh" stop
  say "finished: $1"
  echo "$1" >"$OUT/status"
  if [ -z "${KEEP_RUNNING:-}" ]; then
    # After a failure the machine stays up for a while: a stopped one may not get its GPU back.
    [ "$2" = 0 ] || { say "stopping in ${GRACE:-900} s"; sleep "${GRACE:-900}"; }
    bash "$HERE/deadline.sh" now
  fi
  exit "$2"
}
evaluate() { # name, then run_eval arguments
  local name=$1; shift
  [ -s "$OUT/$name.json" ] && { say "have $name"; return 0; }
  for try in 1 2; do
    say "start $name (try $try)"
    "$PY" scripts/eval/run_eval.py "$@" --out "$OUT/$name.json" >"$OUT/$name.log" 2>&1 && break
    sleep 10
  done
  [ -s "$OUT/$name.json" ] && say "done $name" || { say "FAILED $name"; why "$OUT/$name.log"; return 1; }
}

# 1. Does this machine reproduce the workstation? Same agent, scripted customer.
first=${AGENTS%% *} path=${first#*=}
evaluate "parity-${first%%=*}" --model "${path%@*}" $PARITY_ARGS || finish "parity run failed" 1

# 2. The first candidate that meets the thresholds of ADR-0017.
chosen= unchecked=0
while IFS='|' read -r name model revision share; do
  [ -n "$name" ] || continue
  check=$OUT/customer-check-$name.json
  if [ ! -s "$check" ]; then
    bash "$HERE/customer_server.sh" start "$model" "$revision" "$share" </dev/null ||
      { unchecked=$((unchecked + 1)); continue; }
    "$PY" scripts/benchmark/check_llm_customer.py --url "$CUSTOMER_URL" --model "$model" \
      --revision "$revision" $CHECK_ARGS --out "$check" >"$OUT/customer-check-$name.log" 2>&1 \
      </dev/null || { say "check of $name failed"; why "$OUT/customer-check-$name.log"; unchecked=$((unchecked + 1)); continue; }
  fi
  if grep -q '"accepted": true' "$check"; then
    say "accepted: $name"; chosen="$name|$model|$revision|$share"; break
  fi
  say "rejected: $name"; grep '"ok": false' -B3 "$check" | head -n 20
done <<<"$CANDIDATES"
if [ -z "$chosen" ]; then
  [ $unchecked = 0 ] && finish "no customer model accepted" 0
  finish "no customer model accepted, $unchecked could not be checked" 1
fi

# 3. Every agent with the accepted customer, in the order of the list.
IFS='|' read -r name model revision share <<<"$chosen"
bash "$HERE/customer_server.sh" start "$model" "$revision" "$share" || finish "server failed" 1
failed=0
for agent in $AGENTS; do
  path=${agent#*=} seed=${agent##*@}
  evaluate "dev-${agent%%=*}-customer-$name-sim$seed" --model "${path%@*}" $EVAL_ARGS \
    --gpu-memory-utilization "$AGENT_SHARE" --customer-url "$CUSTOMER_URL" \
    --customer-model "$model" --customer-revision "$revision" --sim-seed "$seed" || failed=1
done
[ $failed = 0 ] && finish "complete" 0 || finish "some evaluations failed" 1
