#!/usr/bin/bash
# Re-certify (cap raised to 48 + reference-K cuts) then re-run zones, all backbones.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/s27_zones.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[zones48 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== K48 + reference-K rerun ==="
say "certify"
env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s27_segment.py" --stage certify-zones >> "$LOG" 2>&1
/usr/bin/grep -q '"certified": true' "$GP/dimzones_battery.json" || { say "CERTIFY FAILED - abort"; exit 1; }
for spec in "7b_v2 native4096" "aim_v2 native4096" "vjepa2_v2 native1664"; do
  set -- $spec
  rm -f "$GP/outputs_v2_${1%%_v2}"/variety_field/$2/dimzones_assignment.parquet 2>/dev/null
  say "START zones_$1"
  env LANDSCAPE_VARIANT=$1 REDUCTION_TAG=$2 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" "$GP/s27_segment.py" --stage zones >> "$LOG" 2>&1
  say "END zones_$1 rc=$?"
done
say "=== K48 rerun done ==="
