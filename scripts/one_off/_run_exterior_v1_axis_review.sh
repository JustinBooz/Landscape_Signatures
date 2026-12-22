#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export SETTLE_S=60 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
AX=$PWD/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/explanatory_axes_20260925
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
exec >> "$PWD/v2_data/logs/exterior_v1_axis_review.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -f "$AX/semantic_k16.done.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-language-axes-20260925.service || { echo 'Language axes stopped before K16';exit 1; }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 8 exterior-v1-axis-review "$PY" scripts/one_off/render_exterior_v1_axis_review.py
