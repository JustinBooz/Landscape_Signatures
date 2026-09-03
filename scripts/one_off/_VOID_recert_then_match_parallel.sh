#!/usr/bin/bash
# Re-certify the SAE match battery (module sha changed by the 2026-08-28
# parallel-null implementation), then launch pairs 2+3 in parallel.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=$R/scripts/one_off/_gated_run.sh
L=$GP/outputs_synthetic/sae_match_battery_run.log
echo "=== re-cert $(date) ===" >> "$L"
( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 SAE_NULL_JOBS=6 \
    "$PY" -m interrogation.sae battery --device cpu >> "$L" 2>&1 )
rc=$?
echo "battery rc=$rc" >> "$L"
[ $rc -ne 0 ] && exit 1
systemd-run --user --unit sae-match-p2 -p ManagedOOMPreference=avoid -p MemoryMax=55G -p Nice=12 \
  --working-directory=$GP --setenv=SAE_NULL_JOBS=4 --setenv=OMP_NUM_THREADS=2 --setenv=CUDA_VISIBLE_DEVICES= \
  bash -c "bash $G 30 match-p2 $PY -m interrogation.sae match --variants '7b_v2,vjepa2_v2' --dict-size 32768 --k 64 --n-perm 500 >> $GP/outputs_v2_7b/interrogation/sae_match_p2.log 2>&1"
systemd-run --user --unit sae-match-p3 -p ManagedOOMPreference=avoid -p MemoryMax=55G -p Nice=12 \
  --working-directory=$GP --setenv=SAE_NULL_JOBS=4 --setenv=OMP_NUM_THREADS=2 --setenv=CUDA_VISIBLE_DEVICES= \
  bash -c "bash $G 30 match-p3 $PY -m interrogation.sae match --variants 'aim_v2,vjepa2_v2' --dict-size 32768 --k 64 --n-perm 500 >> $GP/outputs_v2_7b/interrogation/sae_match_p3.log 2>&1"
systemd-run --user --unit sae-match-p1 -p ManagedOOMPreference=avoid -p MemoryMax=55G -p Nice=12 \
  --working-directory=$GP --setenv=SAE_NULL_JOBS=4 --setenv=OMP_NUM_THREADS=2 --setenv=CUDA_VISIBLE_DEVICES= \
  bash -c "bash $G 30 match-p1 $PY -m interrogation.sae match --variants '7b_v2,aim_v2' --dict-size 32768 --k 64 --n-perm 500 >> $GP/outputs_v2_7b/interrogation/sae_match_p1.log 2>&1"
echo "all THREE pairs relaunched after re-certification" >> "$L"
