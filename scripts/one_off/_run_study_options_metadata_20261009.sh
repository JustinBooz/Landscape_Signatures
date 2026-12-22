#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=/media/jubooz/EXTERNAL_3/human_study_options_20261009
exec >> "$OUT/metadata.log" 2>&1
for R in 512 1024 2048; do
  "$PY" -u scripts/one_off/study_metadata_bundle_20261007.py project --radius "$R" --columns-json "$OUT/columns.json" --out "$OUT/metadata_r$R"
done
