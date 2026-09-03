#!/bin/bash
# VLM-refresh caption WATCHDOG (2026-07-02) — copy of _vlm_watchdog.sh keyed on the
# refresh's own completion marker (the old watchdog exits immediately: its
# FINISH_ALL_DONE + STAGE_B_DONE markers already exist from the Jun run).
# Handles the no-ECC-5090 HANG mode: a caption_archetypes.py worker alive while
# the GPU sits idle >= STALL_LIMIT s gets killed; the driver's progress-gated
# retry relaunches on a fresh CUDA context and resumes from the caption caches.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
source "$REPO/.env" 2>/dev/null
STALL_LIMIT=420
IDLE_UTIL=5
POLL=20
mark(){ echo "[$(date '+%F %T')] $*" | tee -a vlm_refresh_watchdog.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
util(){ nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1; }

mark "=== VLM-refresh watchdog up (PID $$) — kills a caption worker idle >${STALL_LIMIT}s ==="
last_active=$(date +%s)
while true; do
  if [ -f VLM_REFRESH_DONE.marker ]; then
    mark "VLM_REFRESH_DONE present — watchdog done, exiting"; exit 0
  fi
  if ! pgrep -f "caption_archetypes.py" >/dev/null 2>&1; then
    last_active=$(date +%s)
    sleep "$POLL"; continue
  fi
  u=$(util); u=${u:-0}
  now=$(date +%s)
  if [ "$u" -gt "$IDLE_UTIL" ]; then
    last_active=$now
  elif [ $((now - last_active)) -ge "$STALL_LIMIT" ]; then
    mark "STALL: caption worker alive but GPU idle (${u}%) >=${STALL_LIMIT}s — killing for fresh-context resume"
    post ":dog: vlm-refresh watchdog: killed a stalled caption pass (GPU idle ${STALL_LIMIT}s) — driver resumes, no captions lost."
    pkill -9 -f "caption_archetypes.py" 2>/dev/null
    last_active=$(date +%s)
    sleep 45
  fi
  sleep "$POLL"
done
