#!/usr/bin/env bash
# Random-dictionary baseline for the channel-B name validation (decision 3d, 2026-09-17): build the random codes on the
# fit sample (CPU), then run s37b unchanged on them (S36_TAG=random, outputs suffixed _random).
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=../v2_data/logs/s37b_random_baseline.log
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 CUDA_VISIBLE_DEVICES=
echo "[random-baseline $(date '+%F %H:%M:%S')] start" >> "$LOG"
nice -n 10 $PY ../scripts/one_off/_s37b_random_dictionary_baseline.py build >> "$LOG" 2>&1 || { echo "[random-baseline] build FAILED" >> "$LOG"; exit 1; }
S36_TAG=random S37B_OUT_SUFFIX=_random nice -n 10 $PY s37b_channel_b_validation.py run --device cpu --threads 12 >> "$LOG" 2>&1; rc=$?
echo "[random-baseline $(date '+%F %H:%M:%S')] END rc=$rc" >> "$LOG"; exit $rc
