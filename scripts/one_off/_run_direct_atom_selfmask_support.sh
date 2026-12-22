#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=60
export PYTHONPATH=/home/jubooz/landscape_signatures
exec >> v2_data/logs/direct_atom_selfmask_support.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 25 direct-atom-selfmask-support "$PY" scripts/one_off/direct_atom_selfmask_support.py run
