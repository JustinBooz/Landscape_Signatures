#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 SETTLE_S=30
bash scripts/one_off/_gpu_slot.sh 1 mlaxes-memory-recovery bash -c '
 cd /home/jubooz/landscape_signatures/graph_pipeline
 taskset -c 8-11 bash ../scripts/one_off/_gated_run.sh 24 mlaxes-memory-recovery \
 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m explanatory_axes.multilevel.memory_check --card "$MLAXES_CARD" --threads 4
' > v2_data/logs/mlaxes_20261002_memory_recovery.log 2>&1
