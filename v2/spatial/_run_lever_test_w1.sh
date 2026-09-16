#!/bin/bash
# Seven-site quality-lever re-test at W1 (R = 100 m, point level) — user ruling 2026-09-05 (1): the 5-GPU-day quality
# budget goes to levers "each measured on the seven-site test before it is adopted". Arms vs the existing baseline
# (budget 300k → voxel 0.32 m, stride R/√2 = 70.7 m), re-encoded as arm "base" in the same env (tag _lvbase):
#   A  near-field voxel at the cloud spacing (0.2 m): --budget 785398 (π·100²/0.2²)
#   B  denser window overlap: --stride-div 2 (stride 50 m)
#   AB both
# then field_analysis.py on every arm file → FIELD_NOTES_*, and lever_summary.py → LEVER_TEST_NOTES.md.
# GPU 0 (5090) after pass 0; env spatial3d_cu128. Launch only via _gated_run.sh under systemd-run.
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${GPU:-0}; ENV=${ENV:-spatial3d_cu128}   # one env for every card (2026-09-16: env spatial3d is a different instrument)
PY=/home/jubooz/anaconda3/envs/$ENV/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial || exit 1
echo "=== $(date '+%F %T') lever test W1 start (GPU $GPU, env $ENV)"
for T in 2559-1142 2500-1117 2611-1266 2757-1260 2817-1186 2719-1081 2623-1096; do
  for ARM in base A B AB; do   # base = the baseline re-encoded in THIS env (the 09-04 W1 files are spatial3d-era)
    case $ARM in base) X="";; A) X="--budget 785398";; B) X="--stride-div 2";; AB) X="--budget 785398 --stride-div 2";; esac
    CUDA_VISIBLE_DEVICES=$GPU $PY encode_windows.py --encoder utonia --cycle 2024 --level 1 --tile $T --tag _lv$ARM $X 2>&1 | /usr/bin/grep --line-buffered -vE 'Warning|warn'
    echo "=== $(date '+%F %T') lever $T $ARM rc=${PIPESTATUS[0]}"
  done
done
for f in field/utonia*_c2024_W1_r100_lv*_amp.npz; do
  b=$(basename $f .npz); [ -f FIELD_NOTES_$b.md ] && continue
  $PY field_analysis.py "$b" 2>&1 | tail -2; echo "=== $(date '+%F %T') field_analysis $b rc=${PIPESTATUS[0]}"
done
$PY lever_summary.py; rc=$?
echo "=== $(date '+%F %T') LEVER_TEST_END rc=$rc"; exit $rc
