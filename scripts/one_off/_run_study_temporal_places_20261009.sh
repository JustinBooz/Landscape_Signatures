#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=/media/jubooz/EXTERNAL_3/human_study_options_20261009
exec >> "$OUT/temporal_places.log" 2>&1
"$PY" -u scripts/one_off/rank_study_temporal_places_20261009.py predict
"$PY" -u scripts/one_off/rank_study_temporal_places_20261009.py rank
