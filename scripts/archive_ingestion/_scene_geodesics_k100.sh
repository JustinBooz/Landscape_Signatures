#!/usr/bin/bash
# k=100 arm of the scene-level B1 k-sensitivity (re-run: the first attempt
# no-opped on the k=50 arm's checkpoints — GEODESICS_OUT_SUBDIR isolates it).
# Landmarks COPIED from the k=50 arm: same pairs, paired comparison.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/scene_geodesics.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[sg $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
a=$(free -g | awk '/^Mem:/{print $7}')
while [ "$a" -lt 45 ]; do say "waiting: avail=${a}G"; sleep 300; a=$(free -g | awk '/^Mem:/{print $7}'); done
say "START scene_geo_k100_rerun (isolated outdir, shared landmarks)"
env LANDSCAPE_VARIANT=synthetic SYNTH_OUT=$GP/outputs_synthetic/scene_collapsed_7b \
  SYNTH_DIM=4096 REDUCTION_TAG=native4096 GEODESICS_OUT_SUBDIR=native4096_k100 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s07n_geodesics.py" all --k 100 >> "$LOG" 2>&1
say "END scene_geo_k100_rerun rc=$?"
