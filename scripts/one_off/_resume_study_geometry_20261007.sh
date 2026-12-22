#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=12 GDAL_CACHEMAX=128
exec >> /media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1/geometry_resume.log 2>&1
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/resume_study_geometry_diagnostic_20261007.py --mode geometry --radii 512 1024 2048 --workers 3 --threads-per-worker 2
