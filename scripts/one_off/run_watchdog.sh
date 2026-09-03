#!/usr/bin/env bash
# External progress watchdog for a long pipeline run.
#
# Polls output-file progress + parent-process liveness and EXITS the moment it
# detects a stall, an incomplete death, or completion — so its *exit* is the
# alert. It is decoupled from the job's own control flow, so it catches even a
# fully frozen / uninterruptible-D-state process that the job can never report
# on itself (the failure mode that went silent for hours).
#
# Usage:
#   run_watchdog.sh <output_glob> <parent_pattern> <stall_min> <total_expected> [progress_log]
set -u

GLOB="${1:?usage: run_watchdog.sh <glob> <parent_pat> <stall_min> <total_expected> [progress_log]}"
PARENT_PAT="${2:?parent process pattern required}"
STALL_MIN="${3:-40}"
TOTAL="${4:-0}"
PROGRESS_LOG="${5:-}"
POLL=60

count_outputs() { ls $GLOB 2>/dev/null | wc -l | tr -d ' '; }

# k=200 graphs are legitimately much slower (huge graph load under managed
# memory), so widen the stall threshold while a k=200 worker is the active one.
active_threshold() {
  local thr=$STALL_MIN
  if [ -n "$PROGRESS_LOG" ] && [ -f "$PROGRESS_LOG" ]; then
    local k
    k=$(grep "Started PID" "$PROGRESS_LOG" 2>/dev/null | tail -1 | sed -n 's/.*k=\([0-9]*\),.*/\1/p')
    if [ "$k" = "200" ]; then thr=120; fi
  fi
  echo "$thr"
}

echo "[watchdog] START $(date '+%F %T')  glob=$GLOB  parent='$PARENT_PAT'  stall_base=${STALL_MIN}m  expect=$TOTAL"
last_count=$(count_outputs)
last_progress=$(date +%s)
_nb=$(ls -t $GLOB 2>/dev/null | head -1)
last_mt=0; [ -n "$_nb" ] && last_mt=$(stat -c %Y "$_nb" 2>/dev/null || echo 0)
echo "[watchdog] baseline outputs: $last_count/$TOTAL"

while true; do
  if ! pgrep -f "$PARENT_PAT" >/dev/null 2>&1; then
    n=$(count_outputs)
    echo "[watchdog] PARENT_GONE $(date '+%F %T'): $n/$TOTAL outputs present"
    if [ "$TOTAL" -gt 0 ] && [ "$n" -ge "$TOTAL" ]; then
      echo "RESULT: DONE_COMPLETE"
    else
      echo "RESULT: PARENT_DIED_INCOMPLETE"
    fi
    break
  fi

  # Progress = the newest mtime across the glob advancing. This covers BOTH a set
  # of accumulating output files (new file => newer mtime) AND a single growing log
  # file (its mtime advances on each write) — count alone would never change for a
  # lone log and would false-stall.
  newest=$(ls -t $GLOB 2>/dev/null | head -1)
  mt=0; [ -n "$newest" ] && mt=$(stat -c %Y "$newest" 2>/dev/null || echo 0)
  if [ "$mt" -gt "$last_mt" ]; then
    last_mt=$mt
    last_progress=$(date +%s)
    n=$(count_outputs)
    echo "[watchdog] progress $(date '+%T'): $n output(s), newest just updated"
  fi

  thr=$(active_threshold)
  age_min=$(( ($(date +%s) - last_progress) / 60 ))
  if [ "$age_min" -ge "$thr" ]; then
    echo "[watchdog] STALL $(date '+%F %T'): no new output in ${age_min}m (threshold ${thr}m), parent STILL ALIVE"
    echo "[watchdog] GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
    echo "RESULT: STALL"
    break
  fi

  sleep "$POLL"
done
echo "[watchdog] EXIT $(date '+%F %T')"
