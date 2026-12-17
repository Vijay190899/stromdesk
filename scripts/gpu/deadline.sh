#!/usr/bin/env bash
# Stop this RunPod machine after HOURS, whatever is running: bash scripts/gpu/deadline.sh 8
# Detaches itself. `deadline.sh now` stops at once. Files in /workspace survive a stop.
# This is the second safety net; the first is the stop time set in the console (RENTED_GPU.md).
set -uo pipefail
source "$(dirname "$0")/env.sh"
stop_machine() {
  say "stopping the machine"
  if [ -z "${RUNPOD_POD_ID:-}" ]; then say "not a RunPod machine: nothing to stop"; return 0; fi
  for _ in 1 2 3 4 5; do
    curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
      -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" -H 'Content-Type: application/json' \
      -d '{"action":"stop"}' && return 0
    runpodctl pod stop "$RUNPOD_POD_ID" && return 0 # runpodctl 2
    runpodctl stop pod "$RUNPOD_POD_ID" && return 0 # runpodctl 1, still in some templates
    sleep 30
  done
  say "COULD NOT STOP THE MACHINE: stop it in the console"
  return 1
}
case "${1:?hours, or now}" in
  now) stop_machine ;;
  --wait) sleep "$2"; stop_machine ;;
  *)
    seconds=$(awk -v h="$1" 'BEGIN {printf "%d", h * 3600}')
    [ "$seconds" -gt 0 ] || { echo "hours must be a positive number" >&2; exit 2; }
    mkdir -p "$OUT"
    nohup setsid bash "$0" --wait "$seconds" >"$OUT/deadline.log" 2>&1 </dev/null &
    say "this machine stops in $1 h"
    ;;
esac
