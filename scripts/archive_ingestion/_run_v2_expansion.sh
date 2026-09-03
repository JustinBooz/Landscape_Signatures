#!/bin/bash
# _run_v2_expansion.sh — retry driver for the Mapillary expansion scrape.
#
# WHY THIS EXISTS (2026-07-16): v2exp-scrape was a BARE one-shot (Restart=no, ExecStart =
# `python mapillary_expansion_scrape.py --run`). The scraper's own contract is:
#     rc=2  -> "N frames left REQUEUED (transient failures, attempts bumped) — RERUN to retry them.
#               Exiting rc=2 so a driver does not call this COMPLETE."
# ...but NOTHING re-ran it. Every transiently-failed frame (a 500, a timeout, a dropped connection)
# would have been silently absent from the corpus, and the lane would have looked finished. This is
# the exact failure this repo already ate once: a driver did `cmd && echo COMPLETE; exit 0` and
# silently lost ~24k images.
#
# Mirrors _run_v2_campaign.sh (google/apple), which was already protected this way.
#
# RC CONTRACT (mapillary_expansion_scrape.py):
#   0 = drained, nothing outstanding            -> COMPLETE
#   2 = frames requeued (transient)             -> RETRY (this is the whole point of the driver)
#   3 = gate violation OR circuit breaker       -> DO NOT RETRY. rc=3 means the sequence-level
#       camera_type gate's premise is falsified, or the provider cut us off. Retrying would scrape
#       past a broken gate and poison the corpus with frames the gate was supposed to exclude.
#   * = unexpected (incl. the --min-free-gb disk stop, which raises SystemExit -> rc=1) -> RETRY
#       with backoff; a disk stop simply re-stops until space appears, and gives up loudly.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$REPO" || exit 1

for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
  echo "=== [expansion] run attempt $attempt @ $(date -Is) ==="
  "$PY" scripts/archive_ingestion/mapillary_expansion_scrape.py --run
  rc=$?
  case "$rc" in
    0)
      echo "[expansion] CAMPAIGN_COMPLETE @ $(date -Is)"
      exit 0 ;;
    3)
      echo "[expansion] rc=3: GATE VIOLATION or circuit breaker — REFUSING to retry." >&2
      echo "  Either the sequence-level camera_type gate's premise is falsified (frames whose own" >&2
      echo "  camera_type contradicts their sequence's), or the provider tripped the breaker." >&2
      echo "  A retry would scrape past a broken gate. HUMAN DECISION REQUIRED." >&2
      exit 3 ;;
    2)
      echo "[expansion] rc=2: frames REQUEUED (transient) — resuming after $((attempt*300))s" ;;
    *)
      echo "[expansion] rc=$rc: unexpected — resuming after $((attempt*300))s" ;;
  esac
  sleep $((attempt * 300))
done

echo "[expansion] CAMPAIGN_GAVE_UP after 12 attempts — frames remain REQUEUED." >&2
echo "  The expansion corpus is INCOMPLETE. Do not treat M3 as complete until this drains rc=0." >&2
exit 1
