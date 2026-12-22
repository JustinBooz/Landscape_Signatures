#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=12
OUTPUT_ROOT=/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1
exec >> "$OUTPUT_ROOT/neighborhood_run.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_national_study_neighborhoods_20261007.py
sha256sum scripts/one_off/national_study_neighborhoods_20261007.py scripts/one_off/test_national_study_neighborhoods_20261007.py v2/human_study_preparation_completion_20261007.md > "$OUTPUT_ROOT/neighborhood_instrument.sha256"
for STAGE in land population activity buildings; do
 "$PY" -u scripts/one_off/national_study_neighborhoods_20261007.py --out "$OUTPUT_ROOT" --radii 512 1024 2048 --stage "$STAGE" --workers 12
done
