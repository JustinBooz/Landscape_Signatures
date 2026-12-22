#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETTLE_S=5
exec bash scripts/one_off/_gated_run.sh 16 landscape-filter-reference /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/landscape_filter_review.py run --workers 6 >> v2_data/logs/landscape_filter_reference_20260923.log 2>&1
