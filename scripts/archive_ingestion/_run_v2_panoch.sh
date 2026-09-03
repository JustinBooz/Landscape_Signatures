#!/bin/bash
# _run_v2_panoch.sh — dedicated driver for the mapillary_pano_ch download lane (2026-07-16).
#
# A NEW driver file on purpose: the workflow verification flagged that inserting a clause into the
# live _run_v2_campaign.sh corrupts the running google/apple retry loops (bash re-reads a script by
# BYTE OFFSET on resume). So pano_ch gets its own driver + its own isolated output tree
# (v2_data/corrected_crops/mapillary_pano_ch/) + its own per-source flock — fully concurrent with the
# live lanes.
#
# 885,398 NEW Switzerland panos (census is_pano minus the 41,798 v1 mapillary_pano). fov90 only (the
# source forces it via _variants_for, so no --fov-mode flag). equirect->gnomonic needs no intrinsics.
#
# Rate: shares the Mapillary Graph API. Conservative --max-rps so it coexists with the expansion lens
# backfill (running now) without a 429 storm; reproject_fix's AIMD throttles further if Mapillary
# pushes back. Mirrors _run_v2_campaign.sh's 8-attempt retry-with-backoff contract.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$REPO/scripts/archive_ingestion" || exit 1

export REPROJECT_CONN_LIMIT=24 REPROJECT_POOL_WORKERS=4
A=(--source mapillary_pano_ch --workers 12 --tile-rps 48 --max-rps 12)

for attempt in 1 2 3 4 5 6 7 8; do
  echo "=== [mapillary_pano_ch] run attempt $attempt @ $(date -Is) ==="
  "$PY" reproject_fix.py "${A[@]}" && { echo "[mapillary_pano_ch] CAMPAIGN_COMPLETE"; exit 0; }
  rc=$?
  echo "[mapillary_pano_ch] run exited rc=$rc — backing off $((attempt*300))s then resuming"
  sleep $((attempt * 300))
done
echo "[mapillary_pano_ch] CAMPAIGN_GAVE_UP after 8 attempts" >&2
exit 1
