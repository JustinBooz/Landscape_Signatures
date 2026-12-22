#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=60
exec >> v2_data/logs/direct_atom_self_energy.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [[ ! -s /media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/complete.json ]]; do
  systemctl --user is-active --quiet direct-atom-flat-codes-20260925.service || {
    echo 'Flat token code build stopped before completion'; exit 1;
  }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 24 direct-atom-self-energy "$PY" scripts/one_off/direct_atom_self_energy.py run
