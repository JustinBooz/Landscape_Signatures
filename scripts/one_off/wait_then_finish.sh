#!/usr/bin/env bash
# ===========================================================================
# wait_then_finish.sh — block until the live native1280 Leiden run frees the box,
# then run finish_pipeline.sh WITH an integrated stall monitor, so this single
# process exits (and thus alerts) on EITHER completion OR a hang. Lightweight
# (sleep-poll) while waiting; no GPU/CPU contention.
# ===========================================================================
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
SCRIPTS=$REPO/scripts/one_off
LOG=$REPO/cleanrun_finish_pipeline.log
WAIT_PAT=${WAIT_PAT:-"run_pipeline.py --start 4 --end 6"}   # the live native1280 run
STALL_MIN=${STALL_MIN:-60}                                  # alert if log idle this long
TARGET=${1:-both}

say() { echo "[waiter $(date '+%F %T')] $*" | tee -a "$LOG"; }

say "armed. waiting for the native1280 run to exit (pattern: '$WAIT_PAT')."
while pgrep -f "$WAIT_PAT" >/dev/null 2>&1; do sleep 60; done
say "native1280 run has exited. settling 30s before starting CPU rigor."
sleep 30

say "launching finish_pipeline.sh $TARGET"
bash "$SCRIPTS/finish_pipeline.sh" "$TARGET" >>"$LOG" 2>&1 &
FP=$!

# Integrated stall monitor: progress = the finish log's mtime advancing. If the
# log is idle for STALL_MIN while finish_pipeline is still alive, it is hung —
# kill it and exit with a STALL marker (a CPU rigor step cannot be reaped-proof
# like a wedged GPU, so SIGTERM/-KILL is sufficient here).
last_mt=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
last_progress=$(date +%s)
while kill -0 "$FP" 2>/dev/null; do
  sleep 60
  mt=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
  if [ "$mt" -gt "$last_mt" ]; then last_mt=$mt; last_progress=$(date +%s); fi
  idle=$(( ($(date +%s) - last_progress) / 60 ))
  if [ "$idle" -ge "$STALL_MIN" ]; then
    say "STALL: finish_pipeline log idle ${idle}m (threshold ${STALL_MIN}m) — killing it."
    say "GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
    kill "$FP" 2>/dev/null; sleep 5; kill -9 "$FP" 2>/dev/null
    say "RESULT: STALL"
    exit 2
  fi
done
wait "$FP"; rc=$?
say "RESULT: finish_pipeline exited rc=$rc (0 = canonical + rigor completion done)."
exit "$rc"
