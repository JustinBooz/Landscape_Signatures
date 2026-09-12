#!/usr/bin/env bash
# _run_lineage_backfill.sh — s38 extent + s34 local axes on the FD persistent lineages via the shadow root
# (scripts/one_off/build_lineage_shadow.py; certified modules untouched; outputs land in the shadow). Ruling 2026-09-12.
set -u
REPO=/home/jubooz/landscape_signatures; SHADOW=$REPO/v2_data/shadow_lineages; GP=$SHADOW/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/lineage_backfill.log
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 LS_REPO=$SHADOW; unset LANDSCAPE_VARIANT
say(){ echo "[lineage-backfill $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
cd "$GP" || exit 1
for fr in F3 FD; do
  if [ -s "$GP/outputs_v2_7b/env_axes/$fr/extent_summary.parquet" ]; then say "SKIP extent $fr"; else
    say "START extent $fr"; nice -n 10 "$PY" s38_environment_axes.py extent --frame $fr >>"$LOG" 2>&1 || { say "FATAL extent $fr"; exit 1; }; say "DONE extent $fr"; fi
done
for fr in F3 FD; do
  d=local_axes; [ $fr = FD ] && d=local_axes_FD
  if [ -s "$GP/outputs_v2_7b/$d/local_axes_summary.parquet" ]; then say "SKIP local axes $fr"; else
    say "START local axes $fr"; nice -n 10 "$PY" s34_local_axes.py derive --frame $fr >>"$LOG" 2>&1 || { say "FATAL local axes $fr"; exit 1; }; say "DONE local axes $fr"; fi
done
say "DONE — lineage backfill (extent + local axes)"
