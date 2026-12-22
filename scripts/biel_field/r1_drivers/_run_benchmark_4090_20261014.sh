#!/usr/bin/env bash
# Biel field: production-scale speed probe on the idle RTX 4090 (card 1 in PCI order) through the memory gate. Handoff 2026-10-14.
R=/home/jubooz/landscape_signatures; OUT=$R/v2_data/biel_field_engineering_20261014
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd $R && exec bash scripts/one_off/_gated_run.sh 24 biel-field-benchmark /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/biel_field/biel_field.py benchmark --device cuda --workers 6 --depth 8 --batches 60
