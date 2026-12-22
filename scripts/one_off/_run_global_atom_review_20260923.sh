#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETTLE_S=5
while [ ! -f graph_pipeline/outputs_v2_7b/global_atom_landscape_20260923/complete.json ]; do
  if ! systemctl --user is-active --quiet global-atom-landscape-20260923.service; then
    echo 'REFUSED: global atom measurement service stopped before a complete receipt' >> v2_data/logs/global_atom_review_20260923.log
    exit 1
  fi
  sleep 30
done
exec bash scripts/one_off/_gated_run.sh 24 global-atom-review /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/render_global_atom_review.py run --workers 6 >> v2_data/logs/global_atom_review_20260923.log 2>&1
