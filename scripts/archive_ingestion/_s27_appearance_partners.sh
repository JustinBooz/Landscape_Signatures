#!/usr/bin/bash
# Appearance content fields for AIM + vjepa2, then their corrected segmentation.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/s27_appearance.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[s27a $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
run() { local name="$1" var="$2" tag="$3" script="$4" stage="$5"
  say "START $name"
  env LANDSCAPE_VARIANT=$var REDUCTION_TAG=$tag CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
    "$PY" "$GP/$script" --stage "$stage" >> "$LOG" 2>&1
  say "END $name rc=$?"
}
say "=== partner appearance + segment (take 2) ==="
run app_aim aim_v2 native4096 s27_dimension_regions.py appearance
run seg_aim aim_v2 native4096 s27_segment.py segment
run app_vjepa2 vjepa2_v2 native1664 s27_dimension_regions.py appearance
run seg_vjepa2 vjepa2_v2 native1664 s27_segment.py segment
say "=== done ==="
