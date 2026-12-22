#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GDAL_CACHEMAX=64
exec >> /media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1/dem_acquisition.log 2>&1
exec /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/acquire_study_dem_20261007.py --radius 2048 --workers 12
