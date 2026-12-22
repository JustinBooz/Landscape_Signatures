#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export HS_RUN=run_T3_quality_vehicle_pano_summer__reviewed_primary HS_ELIGIBILITY=T3_quality_vehicle_pano_summer HS_URBAN_PROXY=
export HS_RULES=/home/jubooz/landscape_signatures/outputs/human_study_20261001/full_database_sets_20261014/rules_codex_review_v2
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CODE=v2_data/engineering/human_study_finish_20261014
"$PY" -u "$CODE/human_study_database_search_20261014.py" --passes 20
LAST=$(ls -d "outputs/human_study_20261001/full_database_sets_20261014/$HS_RUN"/pass_*/COMPLETE.json | sed 's/.*pass_\([0-9]*\).*/\1/' | sort -n | tail -1)
"$PY" "$CODE/human_study_database_photos_20261014.py" --pass-no "$((10#$LAST))"
"$PY" "$CODE/human_study_database_review_checks_20261014.py" --pass-no "$((10#$LAST))"
