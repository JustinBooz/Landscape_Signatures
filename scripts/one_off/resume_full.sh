#!/usr/bin/env bash
# ===========================================================================
# resume_full.sh — drive the remaining pipeline to completion from the CURRENT
# state (2026-06-03): native1280 kNN done, graphs PARTIAL, Leiden not started;
# native4096 Leiden done, rigor pending.
#
# Sequence (serial, no contention):
#   0. wait out any running user s05_graph.py (avoid file conflicts)
#   1. native1280 s05 — finish the missing graphs (baukultur_vpr, CPU/numba)
#   2. wait for the GPU to be idle, then native1280 s06 — Leiden full grid
#      (rapids_umap, GPU cuGraph + the spawn/bounded-kill wedge fix)
#   3. finish_pipeline.sh both — native4096 rigor FIRST, then native1280, then
#      the joint cross-backbone enrichment (s09c/s07h self-gate GPU vs CPU on
#      free VRAM, so a busy GPU degrades to CPU instead of OOM-ing).
#
# Wrapped in an integrated stall monitor: if the log goes idle for STALL_MIN the
# work is killed and the script exits with RESULT: STALL (so a hang can't go
# silent). Run as a tracked background task.
# ===========================================================================
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
LOG=$REPO/cleanrun_resume_full.log
STALL_MIN=${STALL_MIN:-150}

say() { echo "[resume $(date '+%F %T')] $*" | tee -a "$LOG"; }
gpu_used() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); echo "${v:-0}"; }
wait_gpu_idle() {
  local waited=0
  while [ "$(gpu_used)" -gt 3000 ]; do
    [ $((waited % 600)) -eq 0 ] && say "waiting for GPU idle (<3 GB); currently $(gpu_used) MiB used..."
    sleep 30; waited=$((waited + 30))
  done
  say "GPU idle ($(gpu_used) MiB used)."
}

run_seq() {
  cd "$PIPE" || exit 1
  say "waiting for any running s05_graph.py (yours) to finish..."
  while pgrep -f "s05_graph.py" >/dev/null 2>&1; do sleep 30; done

  # native1280 s05/s06 failures must NOT block the priority native4096 finish —
  # finish_pipeline's vith16plus pass simply skips if its Leiden is not ready.
  say "[native1280] s05 — finishing graphs (baukultur_vpr)"
  LANDSCAPE_VARIANT=vith16plus REDUCTION_TAG=native1280 conda run --no-capture-output \
      -n baukultur_vpr python run_pipeline.py --only 5 >>"$LOG" 2>&1 \
      || say "[native1280] s05 FAILED — continuing (native4096 does not depend on it)"

  wait_gpu_idle
  say "[native1280] s06 — Leiden full grid (rapids_umap GPU cuGraph + spawn fix)"
  LANDSCAPE_VARIANT=vith16plus REDUCTION_TAG=native1280 conda run --no-capture-output \
      -n rapids_umap python run_pipeline.py --only 6 >>"$LOG" 2>&1 \
      || say "[native1280] s06 FAILED — continuing (native4096 does not depend on it)"
  say "[native1280] Leiden phase done (or skipped on failure)."

  say "launching finish_pipeline.sh both (native4096 rigor first)"
  bash "$REPO/scripts/one_off/finish_pipeline.sh" both >>"$LOG" 2>&1
  rc=$?
  say "finish_pipeline exited rc=$rc (0=clean, 3=completed with failed steps — see Slack summary)."
  say "ALL DONE — overnight sequence complete."
}

run_seq &
WORK=$!
last=$(stat -c %Y "$LOG" 2>/dev/null || echo 0); lp=$(date +%s)
while kill -0 "$WORK" 2>/dev/null; do
  sleep 60
  mt=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
  [ "$mt" -gt "$last" ] && { last=$mt; lp=$(date +%s); }
  idle=$(( ($(date +%s) - lp) / 60 ))
  if [ "$idle" -ge "$STALL_MIN" ]; then
    say "STALL: log idle ${idle}m (threshold ${STALL_MIN}m) — killing the work."
    say "GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
    kill "$WORK" 2>/dev/null; sleep 5; kill -9 "$WORK" 2>/dev/null
    say "RESULT: STALL"; exit 2
  fi
done
wait "$WORK"; rc=$?
say "RESULT: resume_full exited rc=$rc (0 = full completion)."
exit "$rc"
