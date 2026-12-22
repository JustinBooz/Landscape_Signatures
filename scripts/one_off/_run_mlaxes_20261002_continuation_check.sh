#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONPATH=$PWD/graph_pipeline
LOG=$PWD/v2_data/logs/mlaxes_20261002_continuation_gpu.log
bash scripts/one_off/_gpu_slot.sh 0 mlaxes-continuation-check bash -c '
  taskset -c 18-21 bash scripts/one_off/_gated_run.sh 6 mlaxes-continuation-check \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q \
  graph_pipeline/explanatory_axes/multilevel/tests/test_selection_production.py \
  graph_pipeline/explanatory_axes/multilevel/tests/test_geo_heads.py \
  graph_pipeline/explanatory_axes/multilevel/tests/test_geo_local.py \
  graph_pipeline/explanatory_axes/multilevel/tests/test_fidelity.py \
  graph_pipeline/explanatory_axes/multilevel/tests/test_dependence.py \
  graph_pipeline/explanatory_axes/multilevel/tests/test_evaluate.py \
  graph_pipeline/explanatory_axes/multilevel/tests/test_territories.py \
  --disable-warnings --maxfail=3
' > "$LOG" 2>&1
