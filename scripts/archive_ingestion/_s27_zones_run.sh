#!/usr/bin/bash
# Certified zones regionalization on the real fields, all three backbones.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/s27_zones.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[zones $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
run() { local name="$1" var="$2" tag="$3"
  say "START $name"
  env LANDSCAPE_VARIANT=$var REDUCTION_TAG=$tag PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" "$GP/s27_segment.py" --stage zones >> "$LOG" 2>&1
  say "END $name rc=$?"
}
say "=== certified zones on real fields ==="
run zones_7b 7b_v2 native4096
run zones_aim aim_v2 native4096
run zones_vjepa2 vjepa2_v2 native1664
say "=== done ==="
