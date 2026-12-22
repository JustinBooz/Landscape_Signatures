#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export SETTLE_S=60 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
BASE=$PWD/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry
LANG=$PWD/v2_data/caption_campaign/targeted/exterior_v1/combined_parent_terms
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
exec >> "$PWD/v2_data/logs/exterior_v1_conditional_names.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -s "$BASE/conditional_axes_20260925/fit.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-conditional-axes-20260925.service || { echo 'Conditional axis producer stopped';exit 1; }
  sleep 45
done
while [ ! -s "$LANG/complete.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-language-axes-20260925.service || { echo 'Caption snapshot producer stopped';exit 1; }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 20 exterior-v1-conditional-names "$PY" scripts/one_off/name_exterior_v1_conditional_axes.py
