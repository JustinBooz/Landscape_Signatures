#!/usr/bin/bash
set -u
R=/home/jubooz/landscape_signatures
LOG=$R/v2_data/logs/preflight_26b.log
echo "[preflight-26b $(date '+%m-%d %H:%M:%S')] start" >> "$LOG"
env LANDSCAPE_VARIANT=7b_v2 HF_HOME=/media/jubooz/DISK_2/hf_cache \
  HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  /home/jubooz/anaconda3/envs/vlm_gemma4/bin/python \
  $R/graph_pipeline/vlm_ablation.py preflight --model gemma4_26b --gpu \
  >> "$LOG" 2>&1
echo "[preflight-26b $(date '+%m-%d %H:%M:%S')] rc=$?" >> "$LOG"
