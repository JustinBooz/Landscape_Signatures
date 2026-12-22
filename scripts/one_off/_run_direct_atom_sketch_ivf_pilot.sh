#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=1 SETTLE_S=60
exec >> v2_data/logs/direct_atom_sketch_ivf_pilot.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 35 direct-atom-sketch-ivf-pilot "$PY" \
  scripts/one_off/direct_atom_sketch_ivf.py pilot
