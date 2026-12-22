#!/usr/bin/env bash
# Same UID/weight/fold baseline arm and numerical comparison.
set -euo pipefail
cd /home/jubooz/landscape_signatures
NEW=graph_pipeline/outputs_v2_vitl_regionfirst_geometry/explanatory_axes_20260924/fit.done.json
AUDIT=graph_pipeline/outputs_v2_vitl_regionfirst_geometry/audit.json
test -s "$NEW" && test -s "$AUDIT"
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export SETTLE_S=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
bash scripts/one_off/_gated_run.sh 20 region-first-matched-axis-bundle \
  "$PY" scripts/one_off/prepare_region_first_matched_axis_control.py run
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_regionfirst_geometry/explanatory_axes_matched_baseline_20260925
bash scripts/one_off/_run_dino_explanatory_axes.sh stats --out "$OUT"
bash scripts/one_off/_run_dino_explanatory_axes.sh fit --out "$OUT"
"$PY" scripts/one_off/compare_region_first_matched_geometry.py
echo 'region-first matched axis baseline + comparison complete'
