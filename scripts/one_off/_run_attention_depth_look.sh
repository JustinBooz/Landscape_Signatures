#!/usr/bin/env bash
# Depth look on the 48 attention quick-look photos (user "yes", 2026-09-21): Depth Anything V2 Large on CPU, descriptive
# only (graph_pipeline/attention_lane/depth_look.py). Launch through the memory-gated queue:
#   systemd-run --user --unit=attention-depth-look --working-directory=/home/jubooz/landscape_signatures \
#     -p ManagedOOMPreference=avoid /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_gated_run.sh 8 \
#     attention-depth-look /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_run_attention_depth_look.sh
# Never edit while running.
set -eu
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline"
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/attention_depth_look.log
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
echo "[attention-depth-look $(date '+%m-%d %H:%M:%S')] start" >> "$LOG"
nice -n 10 $PY attention_lane/depth_look.py >> "$LOG" 2>&1
echo "[attention-depth-look $(date '+%m-%d %H:%M:%S')] done" >> "$LOG"
