#!/usr/bin/bash
# s39 terms with the targeted caption store unioned in (user ruling 2026-09-06 "Targeted caption pass" + 09-06 19:55
# "N = 300, molmo2 first"; store marker landed 2026-09-09 13:34). Re-runs channel A on the enlarged caption set for the
# 7B arm, then refreshes the annex. CPU, single-threaded BLAS; enter through the gate.
set -uo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
LOG=/home/jubooz/landscape_signatures/v2_data/logs/s39_terms_union.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
STORE=/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/regional_atoms
ARM=${ARM:-outputs_v2_7b/regional_atoms}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
echo "[s39-terms-union $(date '+%F %T')] START arm=$ARM store=$STORE" >> "$LOG"
$PY s39_regional_atoms.py terms --variant 7b_v2 --out-dir "$ARM" --force --extra-caption-store "$STORE" >> "$LOG" 2>&1; rc=$?
[ $rc -ne 0 ] && { echo "[s39-terms-union $(date '+%F %T')] TERMS FAILED rc=$rc" >> "$LOG"; exit 2; }
$PY s39_regional_atoms.py report --variant 7b_v2 --out-dir "$ARM" --force >> "$LOG" 2>&1
[ "$ARM" = "outputs_v2_7b/regional_atoms" ] && $PY s39e_regional_atom_annex.py >> "$LOG" 2>&1
echo "[s39-terms-union $(date '+%F %T')] END rc=$?" >> "$LOG"
