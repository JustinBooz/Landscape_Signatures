#!/usr/bin/bash
# molmo2 lane = bootstrap-then-serve. The engine probe gate compares vLLM
# output against SERIAL transformers captions; molmo2 has none yet, so:
# stage 1 generates 100 captions on the registered transformers path (probe
# baseline), stage 2 hands the lane to the vLLM serve driver.
# Usage: _molmo2_bootstrap.sh <gpu>
set -u
GPU=$1
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
# molmo2 runs in ITS OWN env (transformers 4.57.1): the remote-code processor
# passes custom kwargs by name to ProcessorMixin, which vlm_gemma4's 5.10.2
# rejects (TypeError image_use_col_tokens). Preflight + ablation ran here too.
PY_VLM=/home/jubooz/anaconda3/envs/vlm_molmo2/bin/python
LOG=$R/v2_data/logs/campaign_serve_molmo2.log
say() { echo "[molmo2-boot $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
C=$R/v2_data/caption_campaign
N=$(/usr/bin/grep -c '"type": "caption"' "$C/captions/arm-empty_molmo2.jsonl" 2>/dev/null | head -1); [ -z "$N" ] && N=0
if [ "$N" -lt 100 ]; then
  say "bootstrap: $N/100 serial captions — running transformers stint"
  for attempt in $(seq 1 5); do
    env LANDSCAPE_VARIANT=7b_v2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
      CAMPAIGN_FRAMES_DIR=$C CAMPAIGN_JPG_DIR=$C/images \
      CAMPAIGN_OUT_DIR=$C/captions \
      "$PY_VLM" "$GP/vlm_ablation.py" generate --arm empty --model molmo2 \
      --limit 100 >> "$LOG" 2>&1
    rc=$?
    say "bootstrap attempt $attempt rc=$rc"
    N=$(/usr/bin/grep -c '"type": "caption"' "$C/captions/arm-empty_molmo2.jsonl" 2>/dev/null | head -1); [ -z "$N" ] && N=0
    [ "$N" -ge 100 ] && break
    sleep 60
  done
  [ "$N" -lt 100 ] && { say "ABORT: bootstrap could not reach 100 captions"; exit 1; }
fi
say "bootstrap satisfied ($N serial captions) — handing to serve driver"
exec bash $R/scripts/archive_ingestion/_campaign_serve.sh molmo2 $GPU
