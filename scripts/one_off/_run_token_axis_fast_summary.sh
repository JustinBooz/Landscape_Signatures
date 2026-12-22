#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=45
exec >> v2_data/logs/token_axis_fast_summary.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 12 token-axis-fast-summary "$PY" scripts/one_off/token_axis_fast_summary.py run
