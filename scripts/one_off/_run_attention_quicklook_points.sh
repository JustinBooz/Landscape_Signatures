#!/usr/bin/env bash
# Attention quick look, second look (user "yes", 2026-09-21): same 48 photos and maps as the first look; SAM 3 gets
# only a click per spot (no box, no text) and all three nested outlines are kept. CPU only
# (graph_pipeline/attention_lane/quicklook.py sam_points / render_points). Launch through the memory-gated queue:
#   systemd-run --user --unit=attention-quicklook-points --working-directory=/home/jubooz/landscape_signatures \
#     -p ManagedOOMPreference=avoid /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_gated_run.sh 8 \
#     attention-quicklook-points /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_run_attention_quicklook_points.sh
# Never edit while running.
set -eu
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline"
PYV=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
LOG=$REPO/v2_data/logs/attention_quicklook.log
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
echo "[attention-quicklook-points $(date '+%m-%d %H:%M:%S')] start" >> "$LOG"
nice -n 10 $PYV attention_lane/quicklook.py sam_points >> "$LOG" 2>&1
nice -n 10 $PYV attention_lane/quicklook.py render_points >> "$LOG" 2>&1
echo "[attention-quicklook-points $(date '+%m-%d %H:%M:%S')] done" >> "$LOG"
