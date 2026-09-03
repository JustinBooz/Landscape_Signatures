#!/usr/bin/bash
# vjepa2 transitions on the 4090, parallel to AIM on the 5090 (per-variant lock
# in stage_transitions prevents any double-run; the serial queue's later
# vjepa2 job will no-op on the lock or the finished parquet).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/s27_transitions.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[s27t $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
a=$(free -g | awk '/^Mem:/{print $7}')
while [ "$a" -lt 35 ]; do say "waiting: avail=${a}G"; sleep 300; a=$(free -g | awk '/^Mem:/{print $7}'); done
say "START trans_vjepa2_gpu1"
env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s27_dimension_regions.py" --stage transitions >> "$LOG" 2>&1
say "END trans_vjepa2_gpu1 rc=$?"
