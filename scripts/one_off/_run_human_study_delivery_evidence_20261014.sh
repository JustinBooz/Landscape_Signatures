#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export HS_RUN="$1" HS_ELIGIBILITY=T3_quality_vehicle_pano_summer HS_URBAN_PROXY="${2:-}" HS_RULES="/home/jubooz/landscape_signatures/outputs/human_study_20261001/full_database_sets_20261014/$3"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CODE=v2_data/engineering/human_study_finish_20261014
PASS="$4"
"$PY" "$CODE/human_study_database_photos_20261014.py" --pass-no "$PASS"
"$PY" scripts/one_off/human_study_carry_exact_review_20261014.py "$HS_RUN"
"$PY" "$CODE/human_study_database_review_checks_20261014.py" --pass-no "$PASS"
"$PY" "$CODE/human_study_confound_finalists_20261014.py"
"$PY" scripts/one_off/human_study_final_view_sensitivity_20261014.py
