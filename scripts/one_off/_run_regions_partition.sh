#!/bin/bash
# Content regions on the ADAPTIVE PARTITION (ruling 2026-09-16 "get rid of the 1 km convention entirely"; 1-km roots
# untouched as the comparison layer). Chain, each step resumable:
#   0. s44 battery (its code changed: units interface) → CONTENT_REGIONS_CERTIFIED.marker re-pinned
#   1. s39 units in partition mode → outputs_v2_7b/regional_atoms_P/{cells,units/frame_units,units/cell_units}
#   2. s44 fields + regions per frame → outputs_v2_7b/content_regions_P/<frame>/
REPO=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/regions_partition.log; say() { echo "[regions-P $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export PLACE_UNITS=partition OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
cd $REPO/graph_pipeline || exit 1
FRAMES=${FRAMES:-"F3 FD"}
say "START (frames: $FRAMES)"
nice -n 10 $PY s44_content_regions.py battery >> "$LOG" 2>&1 || { say "FATAL s44 battery"; exit 1; }; say "s44 battery PASS"
OUTP=$($PY -c "from interrogation import io as iio; print(iio.out_dir('7b_v2'))")/regional_atoms_P
nice -n 10 $PY s39_regional_atoms.py units --out-dir "$OUTP" >> "$LOG" 2>&1 || { say "FATAL s39 units (partition)"; exit 1; }; say "s39 units (partition) done → $OUTP"
for F in $FRAMES; do
  nice -n 10 $PY s44_content_regions.py fields --frame $F >> "$LOG" 2>&1 || { say "FATAL s44 fields $F"; exit 1; }; say "s44 fields $F done"
  nice -n 10 $PY s44_content_regions.py regions --frame $F >> "$LOG" 2>&1 || { say "FATAL s44 regions $F"; exit 1; }; say "s44 regions $F done"
done
say "REGIONS_PARTITION_END rc=0"
