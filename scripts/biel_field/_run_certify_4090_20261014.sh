#!/usr/bin/env bash
# Biel field: certification (CPU battery, then bounded real-row GPU checks) on the certified RTX 4090 (bound by UUID) through the memory gate.
#   _run_certify_4090_20261014.sh [out_dir]   (default: the generation in biel_field.common.OUT)
R=/home/jubooz/landscape_signatures; OUT=${1:-}
export CUDA_VISIBLE_DEVICES=${GPU_UUID:-GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310} CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd $R && exec bash scripts/one_off/_gated_run.sh 24 biel-field-certify /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/biel_field/biel_field.py certify --device cuda ${OUT:+--out $OUT}
