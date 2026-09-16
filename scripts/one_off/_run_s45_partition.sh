#!/bin/bash
# s45 geographic structure on the ADAPTIVE PARTITION (ruling 2026-09-16): boundaries → subspace (long/short-range
# axes) → types, per frame, reading content_regions_P and writing beside it. CPU only.
REPO=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/s45_partition.log; say() { echo "[s45-P $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export PLACE_UNITS=partition OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
cd $REPO/graph_pipeline || exit 1
for F in ${FRAMES:-F3}; do for C in boundaries subspace types; do
  say "START $C $F"; nice -n 12 $PY s45_geo_structure.py $C --frame $F >> "$LOG" 2>&1 || { say "FATAL $C $F"; exit 1; }; say "done $C $F"
done; done
say "S45_PARTITION_END rc=0"
