#!/usr/bin/bash
set -euo pipefail
ROOT=/home/jubooz/landscape_signatures
cd "$ROOT"
export HS_ELIGIBILITY=T3_quality_vehicle_pano_summer HS_URBAN_PROXY="built_population_$1"
export HS_RUN="run_${HS_ELIGIBILITY}__${HS_URBAN_PROXY}" HS_RULES="$ROOT/outputs/human_study_20261001/full_database_sets_20261014/$2"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CODE="$ROOT/v2_data/engineering/human_study_finish_20261014"
OUT="$ROOT/outputs/human_study_20261001/full_database_sets_20261014/$HS_RUN"
"$PY" "$CODE/human_study_database_review_checks_20261014.py" --regressions-only
"$PY" -u "$CODE/human_study_database_search_20261014.py" --passes "${3:-60}"
LAST=$(ls -d "$OUT"/pass_*/COMPLETE.json | sed 's/.*pass_\([0-9]*\).*/\1/' | sort -n | tail -1)
"$PY" "$CODE/human_study_database_photos_20261014.py" --pass-no "$((10#$LAST))"
"$PY" "$CODE/human_study_database_review_checks_20261014.py" --pass-no "$((10#$LAST))"
echo "REVIEW_CONTINUATION_COMPLETE $HS_RUN $LAST"
