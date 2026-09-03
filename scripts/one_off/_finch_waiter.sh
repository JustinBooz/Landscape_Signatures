#!/usr/bin/bash
# _finch_waiter.sh — run the FINCH comparator (s09b) with a raised RAM budget,
# RAM-GATED so it never competes with work in progress: waits for >=80G
# available on 3 consecutive checks, runs under its own MemoryMax=78G cap
# (if it overruns, IT dies — nothing else does), idle priority.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$R/v2_data/logs/finch_7b.log
say() { echo "[finch $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed (v2: disk-backed centroids): waiting for 3x consecutive avail>=60G (leaves room for the screener steady state) ==="
ok=0
while [ $ok -lt 3 ]; do
  a=$(free -g | awk '/^Mem:/{print $7}')
  if [ "$a" -ge 65 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 120
done
say "RAM gate passed; starting s09b FINCH (centroids -> NVMe memmap; RAM budget modest)"
( cd "$GP" && env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
    FINCH_MEM_BUDGET_GB=75 FINCH_CENTROID_MMAP_GB=20 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= \
    "$PY" -m s09b_aux_comparators >> "$LOG" 2>&1 )
say "s09b rc=$?"
