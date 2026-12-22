#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 SETTLE_S=30
exec >> v2_data/logs/render_token_axis_poles.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 12 render-token-axis-poles "$PY" scripts/one_off/render_token_axis_poles.py run
