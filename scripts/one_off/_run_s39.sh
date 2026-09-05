#!/usr/bin/bash
# s39 regional atoms — real-data run on the existing 7B codes (user 2026-09-05 22:20/22:30). CPU only.
# Steps are checkpointed inside s39_regional_atoms.py (units -> fields -> membership -> classify -> motifs
# -> terms -> report); re-running resumes. Enter ONLY through _gated_run.sh (RAM gate 40 G: codes 9 G + the
# selector subset 5 G + cell_fields copies ~8 G + design 3 G; peak ~28 G).
set -uo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
LOG=/home/jubooz/landscape_signatures/v2_data/logs/s39_regional_atoms.log
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_VISIBLE_DEVICES=""
echo "[s39-driver $(date '+%F %T')] START" >> "$LOG"
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python s39_regional_atoms.py all --variant 7b_v2 --n-perm 500 >> "$LOG" 2>&1
rc=$?
echo "[s39-driver $(date '+%F %T')] END rc=$rc" >> "$LOG"
exit $rc
