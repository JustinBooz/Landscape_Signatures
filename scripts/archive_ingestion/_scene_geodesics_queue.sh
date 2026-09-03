#!/usr/bin/bash
# _scene_geodesics_queue.sh — B1 k-sensitivity arm on the SCENE-LEVEL primary
# estimand (2026-08-12, registered in GEOMETRY_TEST_PROGRAMME §7): geodesic
# distortion at k=50 AND k=100 on the 7.57M-scene set. Purpose: measure whether
# the "folded" verdict survives halving the geographic confinement of the graph
# (k=50 leaves 24.8% of scenes with no neighbour beyond 2 km; k=100 leaves 12.6%).
# Runs beside v2-b1-partners: 10 threads here + 12 there = 22 of 24 cores,
# BLAS pinned to 1 everywhere; RAM-gated at 50 GB free. Never edit while running.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/scene_geodesics.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-50}

say() { echo "[sg $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
gate() {
  while :; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    [ "$a" -ge "$MIN_FREE_GB" ] && return 0
    say "waiting: avail=${a}G (need ${MIN_FREE_GB}G)"; sleep 300
  done
}
run() { local name="$1"; shift; gate; say "START $name"; "$@" >> "$LOG" 2>&1; say "END $name rc=$?"; }

say "=== scene geodesics k-sensitivity queue starting ==="

run scene_geo_k50 env LANDSCAPE_VARIANT=synthetic \
  SYNTH_OUT=$GP/outputs_synthetic/scene_collapsed_7b SYNTH_DIM=4096 \
  REDUCTION_TAG=native4096 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTHONUNBUFFERED=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s07n_geodesics.py" all --k 50

run scene_geo_k100 env LANDSCAPE_VARIANT=synthetic \
  SYNTH_OUT=$GP/outputs_synthetic/scene_collapsed_7b SYNTH_DIM=4096 \
  REDUCTION_TAG=native4096 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTHONUNBUFFERED=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s07n_geodesics.py" all --k 100

say "=== scene geodesics queue done ==="
