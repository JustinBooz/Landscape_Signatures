#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec >> /media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1/reference_survey.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_study_zh_survey_20261007.py
"$PY" -u scripts/one_off/prepare_study_zh_survey_20261007.py
"$PY" -u scripts/one_off/prepare_study_reference_context_20261007.py
