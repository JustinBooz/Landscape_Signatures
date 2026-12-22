#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures/.claude/worktrees/human-study-confound
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
BASE=/home/jubooz/landscape_signatures/outputs/human_study_20261001/full_database_sets_20261014
for Q in 0.8 0.9; do
 export HS_ELIGIBILITY=T3_quality_vehicle_pano_summer HS_URBAN_PROXY=built_population_${Q}
 export HS_RUN=run_${HS_ELIGIBILITY}__${HS_URBAN_PROXY}
 "$PY" scripts/one_off/human_study_database_review_checks_20261014.py --regressions-only
 "$PY" -u scripts/one_off/human_study_database_search_20261014.py --passes 40
 LAST=$(ls -d "$BASE/$HS_RUN"/pass_*/COMPLETE.json | sed 's/.*pass_\([0-9]*\).*/\1/' | sort -n | tail -1)
 "$PY" scripts/one_off/human_study_database_photos_20261014.py --pass-no "$((10#$LAST))"
 "$PY" scripts/one_off/human_study_database_review_checks_20261014.py --pass-no "$((10#$LAST))"
 echo "DENSITY_PROBE_COMPLETE $Q $LAST"
done
