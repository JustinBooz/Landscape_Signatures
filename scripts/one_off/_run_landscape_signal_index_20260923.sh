#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export SETTLE_S=5
exec bash scripts/one_off/_gated_run.sh 16 landscape-signal-full /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/index_landscape_signal.py scan >> v2_data/logs/landscape_signal_index_full_20260923.log 2>&1
