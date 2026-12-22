#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> v2_data/logs/sparse_atom_full_spectrum.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
READY=graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925/moments_complete.json
while [[ ! -s "$READY" ]]; do
  systemctl --user is-active --quiet sparse-atom-full-moments-20260925.service || {
    echo 'Full-corpus sparse atom moments stopped before completion'; exit 1;
  }
  sleep 45
done
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 35 sparse-atom-full-covariance "$PY" scripts/one_off/sparse_atom_full_spectrum.py pass --rank 64 --iteration 0
