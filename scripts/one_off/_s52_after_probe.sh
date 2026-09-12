#!/usr/bin/env bash
# waits for the STL probe unit, then runs the discovery step (s52) on CPU.
REPO=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/s52_stl_discovery.log
while systemctl --user is-active --quiet s51-stl-probe2; do sleep 60; done
[ -s "$REPO/graph_pipeline/outputs_v2_7b/stl_discovery/probe/predictions.parquet" ] || { echo "[s52-waiter $(date '+%m-%d %H:%M:%S')] probe output missing — abort" >> "$LOG"; exit 1; }
cd "$REPO/graph_pipeline" && exec env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 nice -n 10 "$PY" s52_stl_discovery.py run >> "$LOG" 2>&1
