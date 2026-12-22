#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
REPO=$PWD
export SETTLE_S=60 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
REG=$REPO/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/content_regions_native_P_20260925
AX=$REPO/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/explanatory_axes_20260925
exec >> "$REPO/v2_data/logs/exterior_v1_conditional_axes.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -f "$REG/compare.done.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-regions-20260925.service || { echo 'Region producer stopped before comparisons';exit 1; }
  sleep 45
done
while [ ! -f "$AX/fit.done.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-numerical-chain-20260925.service || { echo 'Global axis producer stopped before fit';exit 1; }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 40 exterior-v1-conditional-moments "$PY" scripts/one_off/exterior_v1_conditional_axes.py moments
bash scripts/one_off/_gated_run.sh 20 exterior-v1-conditional-fit "$PY" scripts/one_off/exterior_v1_conditional_axes.py fit
