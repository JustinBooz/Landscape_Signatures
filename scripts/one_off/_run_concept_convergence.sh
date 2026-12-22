#!/usr/bin/env bash
# Concept convergence chain (Goal 7): index -> translate -> converge -> photos -> render; every stage resumable by receipt.
set -u
cd "$(dirname "$0")/../.."
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; S=scripts/one_off/concept_convergence.py; LOG=v2_data/logs/concept_convergence.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=1
for stage in views atom_windows index translate converge photos render; do
  echo "stage $stage start $(date -Is)" >> "$LOG"
  $P $S $stage >> "$LOG" 2>&1 || { echo "stage $stage FAILED $(date -Is)" >> "$LOG"; exit 1; }
  echo "stage $stage done $(date -Is)" >> "$LOG"
done
echo "CONCEPT CHAIN COMPLETE $(date -Is)" >> "$LOG"
