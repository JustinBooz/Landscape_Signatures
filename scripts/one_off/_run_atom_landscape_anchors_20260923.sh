#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 SETTLE_S=5
exec bash scripts/one_off/_gated_run.sh 32 atom-landscape-anchors /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/atom_landscape_anchors.py run --workers 6 >> v2_data/logs/atom_landscape_anchors_20260923.log 2>&1
