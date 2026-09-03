#!/bin/bash
# _run_v2_campaign.sh <source> — Phase 1 production re-crop at the rate-swept settings.
# Resumable: re-invoke freely; the done-ledger + attempts ledger carry state.
set -uo pipefail
S="$1"; REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$REPO/scripts/archive_ingestion"
case "$S" in
  # 2026-07-16: lowered from tile-rps 160 / workers 32 after Google hard-throttled the tile server
  # (2040 503-backoffs, then a 300s-wide breaker trip whose async teardown DEADLOCKED — a zombie
  # reproject_fix with worker threads stuck in futex_do_wait that never reaped, wedging the driver).
  # google is NOT on the critical path (the GPU is), so gentler-but-stable beats fast-but-blocked.
  # 2026-07-16: fov-mode fov90 only. The user chose fov90 as THE kept variant (better quality, the
  # gnomonic-edge-stretch of fov72 was the only fov72 edge and it upsampled softer), so fov72 is dead
  # weight (D14 deletes the losing FOV). Emitting it too would add ~143 GB and risk a disk-full stall
  # of the whole campaign. tile-rps 64 kept from the 2026-07-16 throttle fix.
  google)          A=(--source google --fov-mode original --workers 20 --tile-rps 64 --max-rps 24)
                   export REPROJECT_CONN_LIMIT=32 REPROJECT_POOL_WORKERS=8 ;;
  mapillary_pano)  A=(--source mapillary_pano --fov-mode both --workers 16 --tile-rps 64 --max-rps 16)
                   export REPROJECT_CONN_LIMIT=32 REPROJECT_POOL_WORKERS=4 ;;
  apple)           A=(--source apple)                       # CPU + USB tar-sequential; no network knobs
                   export REPROJECT_POOL_WORKERS=10 ;;
  # No default => A stayed UNSET. bash 5.2 does NOT error on "${A[@]}" for an unset array even
  # under `set -u` (it expands to ZERO args, verified), so reproject_fix.py ran with NO arguments,
  # argparse rejected the required --source, and that exits 2 — the SAME code the circuit breaker
  # uses. The loop below then read a typo as a rate episode and slept 300+600+...+2400s = 3h
  # before giving up. Fail immediately and say what is valid instead.
  *)               echo "[$S] REFUSED: unknown source '$S' — expected google|mapillary_pano|apple." >&2
                   echo "  (bing is DROPPED from v2: catastrophic corruption, lowest value.)" >&2
                   exit 64 ;;
esac
# Retry the whole run on a circuit-breaker abort (rate episode): back off, resume from the ledger.
for attempt in 1 2 3 4 5 6 7 8; do
  echo "=== [$S] run attempt $attempt @ $(date -Is) ==="
  "$PY" reproject_fix.py "${A[@]}" && { echo "[$S] CAMPAIGN_COMPLETE"; exit 0; }
  rc=$?
  echo "[$S] run exited rc=$rc — backing off $((attempt*300))s then resuming"
  sleep $((attempt*300))
done
echo "[$S] CAMPAIGN_GAVE_UP after 8 attempts"; exit 1
