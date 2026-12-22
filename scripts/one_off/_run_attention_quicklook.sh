#!/usr/bin/env bash
# Attention quick look (user go 2026-09-21 "yes, run the 48 photo cpu look"): what the frozen DINOv3 ViT-L looks at in
# 48 fit-sample photos, and what SAM 3 outlines there. CPU only, three passes, each resumable per photo
# (graph_pipeline/attention_lane/quicklook.py). Launch through the memory-gated queue:
#   systemd-run --user --unit=attention-quicklook -p ManagedOOMPreference=avoid \
#     /usr/bin/bash scripts/one_off/_gated_run.sh 8 attention-quicklook /usr/bin/bash scripts/one_off/_run_attention_quicklook.sh
# Never edit while running.
set -eu
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline"
PYD=/home/jubooz/anaconda3/envs/dinotxt/bin/python; PYV=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
LOG=$REPO/v2_data/logs/attention_quicklook.log
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
echo "[attention-quicklook $(date '+%m-%d %H:%M:%S')] start" >> "$LOG"
nice -n 10 $PYD attention_lane/quicklook.py maps >> "$LOG" 2>&1
nice -n 10 $PYV attention_lane/quicklook.py sam >> "$LOG" 2>&1
nice -n 10 $PYV attention_lane/quicklook.py render >> "$LOG" 2>&1
echo "[attention-quicklook $(date '+%m-%d %H:%M:%S')] done" >> "$LOG"
