#!/usr/bin/env bash
# _run_s39_fd_lineages.sh — regional atoms on the FD persistent lineages (backfill ruling 2026-09-12): run -> montages.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/s39_fd_lineages.log
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
say(){ echo "[s39-fd-chain $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
say "START run"; nice -n 10 "$PY" s39_fd_lineages.py run >>"$LOG" 2>&1 || { say "FATAL run"; exit 1; }
say "DONE run; START montages"; nice -n 10 "$PY" s39_fd_lineages.py montages >>"$LOG" 2>&1 || { say "FATAL montages"; exit 1; }
say "DONE — s39 on FD lineages"
