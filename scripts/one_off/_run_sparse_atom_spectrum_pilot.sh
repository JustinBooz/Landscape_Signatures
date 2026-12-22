#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=30
export CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/sparse_atom_spectrum_pilot.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 12 sparse-atom-spectrum-pilot "$PY" \
  scripts/one_off/sparse_atom_exact_spectrum.py pilot
echo "spectrum pilot done $(date -Is)"
