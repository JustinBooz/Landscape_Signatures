#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$R/v2_data/biel_local_launch_20261013
cd "$R"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>"$OUT/driver.lock"
flock -n 9
# The memory gate supervises this entire process. Do not touch other services.
for stage in fit evaluate; do
  "$PY" -u scripts/cloud/biel/local_v3_validation.py "$stage" --out "$OUT/certification"
done
"$PY" -u scripts/cloud/biel/local_v3_validation.py evaluate --out "$OUT/certification" --untrained
