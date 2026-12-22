#!/usr/bin/env bash
# Second-card ladder worker of local_extensions (Claude, 2026-10-12; user: full results, two-card complete-ladder queue).
# Runs the stage script exactly as the main driver does (same adapters, same environment, copied line for line from
# _run_mlaxes_local2048_local_fast_20261010.sh) with MLAXES_LOCAL_ROLE=worker on card 1: local_fast.run then claims and runs
# complete context ladders (configuration first, then content, from the last context backwards) and writes only the contexts'
# own records. The coordinator (main driver, card 0) gathers them, freezes the claims and reads the test block once.
# No receipt is moved or written here; the stage script's final verify fails for the worker by design (no receipt), so a
# worker that has nothing left to claim exits non-zero and the loop below stops after three attempts without progress.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$PWD/graph_pipeline
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 SETTLE_S=5
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 MLAXES_THREADS=8
export GEO_LARGE_LOCAL=1
export GEO_LARGE_RESULT_ROOTS=/media/jubooz/Data_1/cloud_axis_structure_20261006/cloud_recovery_h4wyfp8p2yx8dn/fine_20261006:/media/jubooz/Data_1/cloud_axis_structure_20261005
export MLAXES_GEO_HOURS=48
export MLAXES_TRANCHE_JOINT=none
export MLAXES_GEO_STORAGE_RESERVE_GIB=20
export MLAXES_TWO_COMPONENT=1
export MLAXES_CALIBRATE_PRIMARY_ONLY=1
export MLAXES_DEFER_PLACE_CALIBRATION=1
export MLAXES_ROOT_CAP_GB=600
unset MLAXES_GEO_CLOUD_CONFIG
export MLAXES_LOCAL_HOURS=100000
export MLAXES_LOCAL_BATCH=1024 MLAXES_LOCAL_CONFIG_BATCH=256 MLAXES_LOCAL_OVERSAMPLE=24
export MLAXES_LOCAL_THETA_DIR=/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_theta MLAXES_LOCAL_THETA_CAP_GB=400
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# worker role
export MLAXES_LOCAL_ROLE=worker MLAXES_CARD=1 MLAXES_STAGE_LOCK=local_extensions_ladder_worker
export MLAXES_LADDER_ROUTES=configuration,content MLAXES_LOCAL_GRAM_KEEP=2
progress() { /usr/bin/grep -rl --include='development.json' '"status": "complete"' /media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/local 2>/dev/null | wc -l; }
fails=0; last=$(progress)
while true; do
  "$PY" -m explanatory_axes.multilevel.certify_release --verify || { echo "[$(date -Iseconds)] preflight certificate does not verify; worker waits"; sleep 300; continue; }
  echo "[$(date -Iseconds)] START ladder worker (card 1; complete context records so far: $last)"
  bash scripts/one_off/_gated_run.sh 24 "mlaxes-local2048-local-ladder-worker" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py local_extensions
  now=$(progress); if [ "$now" -gt "$last" ]; then fails=0; else fails=$((fails+1)); fi; last=$now
  echo "[$(date -Iseconds)] ladder worker exited; complete context records $now; attempts without progress: $fails"
  if [ -f /media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/local/9cccd25cb955-7777ac27c7e4ac28/claims.json ]; then echo "[$(date -Iseconds)] claims frozen; worker done"; exit 0; fi
  if [ $fails -ge 3 ]; then echo "[$(date -Iseconds)] worker STOPPED: three attempts without progress"; exit 1; fi
  sleep 60
done
