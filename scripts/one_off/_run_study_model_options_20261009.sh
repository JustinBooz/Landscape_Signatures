#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=/media/jubooz/EXTERNAL_3/human_study_options_20261009
exec >> "$OUT/model.log" 2>&1
"$PY" scripts/one_off/build_study_model_options_20261009.py test
"$PY" -u scripts/one_off/study_score_reader_acceleration_20261009.py
