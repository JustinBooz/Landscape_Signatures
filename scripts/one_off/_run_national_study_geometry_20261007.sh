#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=12 GDAL_CACHEMAX=128
OUTPUT_ROOT=/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1
exec >> "$OUTPUT_ROOT/geometry_run.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_national_study_geometry_20261007.py
sha256sum scripts/one_off/national_study_geometry_20261007.py scripts/one_off/test_national_study_geometry_20261007.py v2/human_study_preparation_completion_20261007.md > "$OUTPUT_ROOT/geometry_instrument.sha256"
"$PY" -u scripts/one_off/national_study_geometry_20261007.py --out /media/jubooz/EXTERNAL_3/human_study_preparation_20261007/geometry_engineering --captures "$OUTPUT_ROOT/captures" --mode geometry --tile-key 335 155 --radii 512 1024 2048 --workers 1 --threads-per-worker 12
for MODE in rasters geometry; do
 "$PY" -u scripts/one_off/national_study_geometry_20261007.py --out "$OUTPUT_ROOT" --mode "$MODE" --radii 512 1024 2048 --workers 3 --threads-per-worker 4
done
