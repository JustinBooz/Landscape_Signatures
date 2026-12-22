#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=90
exec >> v2_data/logs/masked_view_bridge.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 10 masked-view-prepare "$PY" scripts/one_off/masked_view_bridge.py prepare
bash scripts/one_off/_gated_run.sh 20 masked-view-pairs "$PY" scripts/one_off/masked_view_bridge.py compute
bash scripts/one_off/_gated_run.sh 12 masked-view-fit "$PY" scripts/one_off/masked_view_bridge.py fit
