#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=60
exec >> v2_data/logs/sparse_atom_full_moments.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
READY=/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/complete.json
while [[ ! -s "$READY" ]]; do
  systemctl --user is-active --quiet direct-atom-flat-codes-20260925.service || {
    echo 'Flat sparse code archive stopped before completion'; exit 1;
  }
  sleep 45
done
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 20 sparse-atom-full-moments "$PY" scripts/one_off/sparse_atom_full_moments.py run
