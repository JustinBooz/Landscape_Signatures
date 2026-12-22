#!/usr/bin/bash
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
RUNNER=$REPO/scripts/one_off/rebuild_adaptive_fixedkey.py
export PLACE_UNITS=partition CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO/graph_pipeline"
exec >> "$REPO/v2_data/logs/adaptive_fixedkey_20260922.log" 2>&1
"$PY" "$RUNNER" preflight
for frame in F3 FD RAW; do
  for stage in fields regions; do
    bash "$REPO/scripts/one_off/_gated_run.sh" 60 "adaptive-fixedkey-$frame-$stage" nice -n 10 "$PY" "$RUNNER" "$stage" --frame "$frame"
  done
done
bash "$REPO/scripts/one_off/_gated_run.sh" 12 adaptive-fixedkey-persist nice -n 10 "$PY" "$RUNNER" persist
