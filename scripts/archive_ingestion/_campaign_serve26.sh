#!/usr/bin/bash
# 26B HEADLINE lane — pooled vLLM serve (PP=2 across 5090+4090, bf16, no
# quantization; criteria amendment headline_26b). Uneven layer partition
# 17/13 (30 layers; ~28.3 GB stage0 + vision tower vs ~21.7 GB stage1).
# Weights live in the Data_1 cache (HF_HOME). Probe gate + refusal-reroll
# policy apply as on every lane.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
ENVBIN=/home/jubooz/anaconda3/envs/vllm_serve/bin
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$R/v2_data/logs/campaign_serve_gemma4_26b.log
SLOG=$R/v2_data/logs/serve_gemma4_26b_server.log
HFID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PORT=8794; K=8
say() { echo "[serve-26b $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT

for attempt in $(seq 1 30); do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
    HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PP_LAYER_PARTITION="17,13" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$ENVBIN/vllm" serve "$HFID" --revision "$REV" --dtype bfloat16 \
    --pipeline-parallel-size 2 --port $PORT --max-model-len 3072 \
    --max-num-seqs 8 --max-num-batched-tokens 2560 --cpu-offload-gb 3 --gpu-memory-utilization 0.92 --enforce-eager \
    >> "$SLOG" 2>&1 &
  SERVER_PID=$!
  ok=0
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 10
  done
  if [ $ok -ne 1 ]; then
    say "attempt $attempt: server failed to become healthy"
    cleanup; SERVER_PID=""; sleep 60; continue
  fi
  say "attempt $attempt: server healthy"
  PROBE=$($PY - <<EOF
import glob, json
hits = sorted(glob.glob("$R/v2_data/caption_campaign/probes/engine_probe_gemma4_26b_*.json"))
print("PASS" if any(json.load(open(h)).get("verdict") == "PASS" for h in hits) else "NEED")
EOF
)
  if [ "$PROBE" != "PASS" ]; then
    env LANDSCAPE_VARIANT=7b_v2 "$PY" "$GP/s30_serve_lane.py" --model gemma4_26b \
      --served-model "$HFID" --port $PORT --probe >> "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then say "attempt $attempt: PROBE ERROR rc=$rc"; cleanup; SERVER_PID=""; sleep 60; continue; fi
    PROBE=$($PY - <<EOF
import glob, json
hits = sorted(glob.glob("$R/v2_data/caption_campaign/probes/engine_probe_gemma4_26b_*.json"))
print("PASS" if any(json.load(open(h)).get("verdict") == "PASS" for h in hits) else "FAIL")
EOF
)
    [ "$PROBE" != "PASS" ] && { say "ABORT: engine probe FAIL — refusing generation"; exit 4; }
    say "engine probe PASS"
  fi
  env LANDSCAPE_VARIANT=7b_v2 "$PY" "$GP/s30_serve_lane.py" --model gemma4_26b \
    --served-model "$HFID" --port $PORT --concurrency $K >> "$LOG" 2>&1
  rc=$?
  say "attempt $attempt client rc=$rc"
  cleanup; SERVER_PID=""
  [ $rc -eq 0 ] && exit 0
  sleep 60
done
say "ABORT: 30 attempts exhausted"
exit 1
