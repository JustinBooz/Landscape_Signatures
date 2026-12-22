#!/usr/bin/env bash
# Attention campaign stage 1 (Goal 8): eligibility audit chain, resumable by receipts. CPU; ~10 GB RAM; reads the 8 GB score store once.
set -u
cd "$(dirname "$0")/../.."
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; S=scripts/one_off/attention_eligibility_audit.py; LOG=v2_data/logs/attention_eligibility.log
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for stage in rows sweep support maps report; do
  echo "stage $stage start $(date -Is)" >> "$LOG"
  $P $S $stage >> "$LOG" 2>&1 || { echo "stage $stage FAILED $(date -Is)" >> "$LOG"; exit 1; }
  echo "stage $stage done $(date -Is)" >> "$LOG"
done
echo "ELIGIBILITY CHAIN COMPLETE $(date -Is)" >> "$LOG"
