#!/usr/bin/bash
# Campaign Ø caption lane. Args: MODEL GPU_INDEX. Resilient relaunch (CUDA
# faults abort for fresh context; done work skipped via append-only jsonl).
set -u
MODEL=$1; GPU=$2
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
LOG=$R/v2_data/logs/campaign_gen_${MODEL}.log
say() { echo "[camp-$MODEL $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== campaign generation lane start (gpu $GPU) ==="
for attempt in $(seq 1 30); do
  env LANDSCAPE_VARIANT=7b_v2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
    CAMPAIGN_FRAMES_DIR=$R/v2_data/caption_campaign \
    CAMPAIGN_JPG_DIR=$R/v2_data/caption_campaign/images \
    CAMPAIGN_OUT_DIR=$R/v2_data/caption_campaign/captions \
    "$PY_VLM" "$GP/vlm_ablation.py" generate --arm empty --model $MODEL \
    >> "$LOG" 2>&1
  rc=$?
  say "attempt $attempt rc=$rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
say "=== lane done ==="
