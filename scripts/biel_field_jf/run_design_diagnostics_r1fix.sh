#!/usr/bin/env bash
# The bounded design diagnostics rerun with the estimator corrected after design review r1 (physical factor identities, node-pair record
# design, ratio eligibility). CPU only, read-only inputs; launched under systemd-run with a memory cap and a low OOM priority.
set -u
cd /home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; S=scripts/biel_field_jf/design_diagnostics_jf.py
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONWARNINGS=ignore
L=v2_data/biel_joint_field_engineering_20261021/design/diagnostics/run_r1fix.log; rc=0
step(){ echo "[$(date '+%H:%M:%S')] start: $*" >> $L; $PY $S "$@" >> $L 2>&1; r=$?; echo "[$(date '+%H:%M:%S')] rc=$r: $*" >> $L; [ $r = 0 ] || rc=1; }
step views --protocol campaign_fold:3
for k in 0 1 2 3 4; do step recurring --protocol campaign_fold:$k; done
step variogram --protocol campaign_fold:3 --pairs 3000
step support --protocol campaign_fold:3 --nodes 200
step support --protocol campaign_fold:2 --nodes 200
step capacity --protocol campaign_fold:3 --nodes 200
step aggregation --protocol campaign_fold:3 --nodes 150
echo "[$(date '+%H:%M:%S')] ALL DONE rc=$rc" >> $L; exit $rc
