#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$R/graph_pipeline OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export MLAXES_UNIT=mlaxes-20261003-parallel-refits
exec >> "$R/v2_data/logs/mlaxes_20261003_parallel_refits.log" 2>&1
export IDLE_MIN=0 POLL=5 SETTLE_S=5
bash "$R/scripts/one_off/_gpu_slot.sh" 0 mlaxes-selected-parallel-refits bash -c '
  set -euo pipefail
  R=/home/jubooz/landscape_signatures
  PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
  cd "$R/graph_pipeline"
  taskset -c 0-7 bash ../scripts/one_off/_gated_run.sh 32 mlaxes-selected-parallel-refits \
    "$PY" -u "$R/scripts/one_off/mlaxes_parallel_refits_20261003.py"
'
