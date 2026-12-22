#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/dino_axis_half_refit.py run
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/build_dino_axis_dossier.py
