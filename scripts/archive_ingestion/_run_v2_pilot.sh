#!/bin/bash
# _run_v2_pilot.sh <source> — D13 launch-gate pilot: 3-pano live smoke, then the registered
# 2000-pano seeded attrition/throughput pilot. Logs to v2_data/logs/pilot_<source>.log.
set -euo pipefail
SRC="$1"; REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$REPO/scripts/archive_ingestion"
echo "[pilot:$SRC] smoke --limit 3 ..."
"$PY" reproject_fix.py --source "$SRC" --limit 3
echo "[pilot:$SRC] smoke OK; starting --pilot 2000 --pilot-seed 0 ..."
T0=$(date +%s)
"$PY" reproject_fix.py --source "$SRC" --pilot 2000 --pilot-seed 0
echo "[pilot:$SRC] PILOT DONE in $(( $(date +%s) - T0 ))s"
