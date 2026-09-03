#!/bin/bash
# VLM caption WATCHDOG (2026-06-09). The no-ECC RTX 5090 + nightly torch occasionally either
# CRASHES (CUDA fault — handled IN-CODE: caption_archetypes aborts + the driver's retry resumes)
# or HANGS on a CPU-fallback stall (one core pegged, GPU idle — NOT a raised exception, so the
# in-code path can't catch it). This watchdog handles the HANG: if a `caption_archetypes.py`
# worker is alive but the GPU has been idle for STALL_LIMIT seconds, kill it so the driver's
# `step` retry relaunches on a fresh context (caption_archetypes resumes from the last good
# caption — nothing re-done). Covers BOTH phases: the image-level VLM (finish-all) and Stage B
# region captioning (stage-b). Exits once both are done. Self-heals via systemd Restart.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
source "$REPO/.env" 2>/dev/null
STALL_LIMIT=420     # kill if the GPU is idle this long (s) while a caption worker is alive (7 min;
                    # margin above the worst legit idle = a ~1-min model load)
IDLE_UTIL=5         # GPU util (%) at/below which the card counts as idle
POLL=20
mark(){ echo "[$(date '+%F %T')] $*" | tee -a vlm_watchdog.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
util(){ nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1; }

mark "=== VLM watchdog up (PID $$) — kills a caption worker idle >${STALL_LIMIT}s for a fresh-context resume ==="
last_active=$(date +%s)
while true; do
  if [ -f FINISH_ALL_DONE.marker ] && [ -f STAGE_B_DONE.marker ]; then
    mark "FINISH_ALL_DONE + STAGE_B_DONE both present — watchdog done, exiting"; exit 0
  fi
  # is a caption worker running? (matches both the conda-run wrapper and the model python)
  if ! pgrep -f "caption_archetypes.py" >/dev/null 2>&1; then
    last_active=$(date +%s)          # nothing to watch -> reset the idle clock
    sleep "$POLL"; continue
  fi
  u=$(util); u=${u:-0}
  now=$(date +%s)
  if [ "$u" -gt "$IDLE_UTIL" ]; then
    last_active=$now                 # GPU is working -> alive
  elif [ $((now - last_active)) -ge "$STALL_LIMIT" ]; then
    mark "STALL: caption worker alive but GPU idle (${u}%) for >=${STALL_LIMIT}s — killing all "
    mark "caption_archetypes processes so the driver retry resumes on a fresh CUDA context"
    post ":dog: VLM watchdog: killed a stalled caption pass (GPU idle ${STALL_LIMIT}s) — driver resumes on a fresh context (no captions lost)."
    pkill -9 -f "caption_archetypes.py" 2>/dev/null
    last_active=$(date +%s)
    sleep 45                         # let the driver's retry relaunch before we watch again
  fi
  sleep "$POLL"
done
