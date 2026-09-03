#!/usr/bin/bash
# 26B lane = bootstrap-then-serve (molmo2 pattern): 100 captions on the
# preflight-validated pooled transformers path (probe baseline), then the
# PP=2 vLLM serve driver. Requires: preflight PASS + Ø template amendment
# (vlm_ablation generate enforces both).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
LOG=$R/v2_data/logs/campaign_serve_gemma4_26b.log
say() { echo "[26b-boot $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
C=$R/v2_data/caption_campaign
N=$(/usr/bin/grep -c '"type": "caption"' "$C/captions/arm-empty_gemma4_26b.jsonl" 2>/dev/null | head -1); [ -z "$N" ] && N=0
if [ "$N" -lt 100 ]; then
  say "bootstrap: $N/100 serial captions — running pooled transformers stint"
  for attempt in $(seq 1 5); do
    env LANDSCAPE_VARIANT=7b_v2 HF_HOME=/media/jubooz/DISK_2/hf_cache \
      HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
      CAMPAIGN_FRAMES_DIR=$C CAMPAIGN_JPG_DIR=$C/images \
      CAMPAIGN_OUT_DIR=$C/captions \
      "$PY_VLM" "$GP/vlm_ablation.py" generate --arm empty --model gemma4_26b \
      --limit 100 >> "$LOG" 2>&1
    rc=$?
    say "bootstrap attempt $attempt rc=$rc"
    N=$(/usr/bin/grep -c '"type": "caption"' "$C/captions/arm-empty_gemma4_26b.jsonl" 2>/dev/null | head -1); [ -z "$N" ] && N=0
    [ "$N" -ge 100 ] && break
    sleep 60
  done
  [ "$N" -lt 100 ] && { say "ABORT: bootstrap could not reach 100 captions"; exit 1; }
fi
say "bootstrap satisfied ($N serial captions) — handing to serve driver"
exec bash $R/scripts/archive_ingestion/_campaign_serve26.sh
