#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/zug_wsl/alignment.py prepare
"$PY" scripts/zug_wsl/alignment.py probe --threads 4
"$PY" scripts/zug_wsl/raw_dino_comparison.py --threads 4
