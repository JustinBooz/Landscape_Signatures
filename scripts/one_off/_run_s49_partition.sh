#!/bin/bash
# s49 on the ADAPTIVE PARTITION: persistent lineages across F3 + FD region ladders, then the STL check (cell probe with
# 5-km centroid blocks, boundary alignment). Waits for content_regions_P/FD/regions.parquet (the FD regions run). CPU.
REPO=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/s49_partition.log; say() { echo "[s49-P $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export PLACE_UNITS=partition OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
cd $REPO/graph_pipeline || exit 1
LAST=${FRAMES:-F3,FD,RAW}; LAST=${LAST##*,}; until [ -f outputs_v2_7b/content_regions_P/$LAST/regions.parquet ]; do sleep 300; done
say "$LAST regions present — START persist (frames ${FRAMES:-F3,FD,RAW})"; nice -n 12 $PY s49_persistence_stl.py persist --frames ${FRAMES:-F3,FD,RAW} >> "$LOG" 2>&1 || { say "FATAL persist"; exit 1; }; say "done persist"
say "START stl"; nice -n 12 $PY s49_persistence_stl.py stl --frames ${FRAMES:-F3,FD,RAW} >> "$LOG" 2>&1 || { say "FATAL stl"; exit 1; }; say "done stl"
say "S49_PARTITION_END rc=0"
