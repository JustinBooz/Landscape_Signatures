#!/usr/bin/env bash
# Channel-B name validation (region_term_scoring_prereg Amendment 3, user 2026-09-15 "fix source 2"): CPU, 8 threads.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=../v2_data/logs/s37b_validation.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
echo "[s37b-driver $(date '+%F %H:%M:%S')] start" >> "$LOG"
$PY s37b_channel_b_validation.py run --device cpu --threads 8 >> "$LOG" 2>&1; rc=$?
echo "[s37b-driver $(date '+%F %H:%M:%S')] END rc=$rc" >> "$LOG"; exit $rc
