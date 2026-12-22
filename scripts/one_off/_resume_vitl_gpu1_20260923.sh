#!/usr/bin/bash
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
RUN=$REPO/scripts/one_off/vitl_region_discovery.py
GPU=$REPO/scripts/one_off/gpu_native_region_runner.py
export PLACE_UNITS=partition PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310
cd "$REPO/graph_pipeline"
exec >> "$REPO/v2_data/logs/vitl_discovery_resume_20260923.log" 2>&1
"$PY" "$RUN" preflight
bash "$REPO/scripts/one_off/_gated_run.sh" 60 vitl-native-regions-gpu nice -n 10 "$PY" "$GPU" vitl regions --gpu 0
for stage in persist compare; do
  bash "$REPO/scripts/one_off/_gated_run.sh" 60 "vitl-native-$stage" nice -n 10 "$PY" "$RUN" "$stage"
done
