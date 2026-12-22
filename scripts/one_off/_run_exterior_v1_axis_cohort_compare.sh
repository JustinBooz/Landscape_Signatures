#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export SETTLE_S=60 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
BASE=$PWD/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry
A=$BASE/explanatory_axes_20260925
B=$BASE/explanatory_axes_all_20260925
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
exec >> "$PWD/v2_data/logs/exterior_v1_axis_cohort_compare.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
for spec in "$A/semantic_k128.done.json:vitl-exterior-v1-language-axes-20260925.service" "$B/semantic_k128.done.json:vitl-exterior-v1-all-axes-20260925.service"; do
  path=${spec%%:*};unit=${spec#*:}
  while [ ! -f "$path" ]; do
    systemctl --user is-active --quiet "$unit" || { echo "Axis producer stopped: $unit";exit 1; }
    sleep 45
  done
done
bash scripts/one_off/_gated_run.sh 8 exterior-v1-axis-cohort-compare "$PY" scripts/one_off/compare_exterior_v1_axis_cohorts.py
