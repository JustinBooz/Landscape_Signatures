#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=1 SETTLE_S=60
exec >> v2_data/logs/direct_atom_spatial_sketch_audit.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
READY=/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_20260925/complete.json
while [[ ! -s "$READY" ]]; do
  systemctl --user is-active --quiet direct-atom-spatial-sketch-20260925.service || {
    echo 'Atom-derived spatial sketch stopped before completion'; exit 1;
  }
  sleep 60
done
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 35 direct-atom-spatial-sketch-audit "$PY" \
  scripts/one_off/direct_atom_spatial_sketch_audit.py run
