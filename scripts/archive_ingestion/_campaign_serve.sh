#!/usr/bin/bash
# Campaign caption lane over vLLM bf16 serving (engine throughput upgrade,
# user-directed 2026-08-14). Usage: _campaign_serve.sh <model> <gpu>
# Same pinned weights/revisions + registered decode; transport change only.
# Engine-build probe gate enforced by the client (refuses without PASS).
set -u
MODEL=$1; GPU=$2
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
ENVBIN=/home/jubooz/anaconda3/envs/vllm_serve/bin
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$R/v2_data/logs/campaign_serve_${MODEL}.log
SLOG=$R/v2_data/logs/serve_${MODEL}_server.log
EXTRA=""
MAXLEN=4096
GPUUTIL=0.90
case $MODEL in
  # gemma4 unified: needs transformers==5.14.1 in the serving env (vllm#51744
  # — the 5.15 heterogeneity guard breaks vLLM introspection; vLLM's own
  # gemma4_unified path is per-layer-correct). No hf-overrides.
  gemma4) PORT=8791; SEQS=12; K=6;;
  qwen35) PORT=8792; SEQS=8;  K=6;;
  # molmo2: custom remote code + 4,067 vision tokens PER IMAGE (multi-crop) +
  # heavy KV (~0.5 MB/token, float32 attention) — context 5120 = image + 512
  # out + scaffolding; util 0.95 + eager to free the KV it needs on 24 GB.
  # util 0.95 died mid-run after 47 min (suspected fragmentation creep with
  # eager + variable batch shapes); 0.93 + expandable_segments is the retry.
  molmo2) PORT=8793; SEQS=4;  K=4; MAXLEN=5120; GPUUTIL=0.93
          EXTRA='--trust-remote-code --max-num-batched-tokens 8192 --enforce-eager';;
  *) echo "unknown model $MODEL" >&2; exit 2;;
esac
say() { echo "[serve-$MODEL $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

read -r HFID REV <<< "$($PY - <<EOF
import sys; sys.path.insert(0, "$GP")
from vlm_ablation import MODEL_MAP
import caption_archetypes as CA
m = CA.MODELS[MODEL_MAP["$MODEL"]]
print(m["id"], m["revision"])
EOF
)"
[ -z "$HFID" ] && { say "ABORT: registry resolution failed"; exit 3; }
say "model=$HFID rev=$REV gpu=$GPU port=$PORT"

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT

for attempt in $(seq 1 30); do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
    VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$ENVBIN/vllm" serve "$HFID" --revision "$REV" --dtype bfloat16 \
    --port $PORT --max-model-len $MAXLEN --max-num-seqs $SEQS \
    --gpu-memory-utilization $GPUUTIL $EXTRA >> "$SLOG" 2>&1 &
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
hits = sorted(glob.glob("$R/v2_data/caption_campaign/probes/engine_probe_${MODEL}_*.json"))
print("PASS" if any(json.load(open(h)).get("verdict") == "PASS" for h in hits) else "NEED")
EOF
)
  if [ "$PROBE" != "PASS" ]; then
    env LANDSCAPE_VARIANT=7b_v2 "$PY" "$GP/s30_serve_lane.py" --model $MODEL \
      --served-model "$HFID" --port $PORT --probe >> "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then say "attempt $attempt: PROBE ERROR rc=$rc"; cleanup; SERVER_PID=""; sleep 60; continue; fi
    PROBE=$($PY - <<EOF
import glob, json
hits = sorted(glob.glob("$R/v2_data/caption_campaign/probes/engine_probe_${MODEL}_*.json"))
print("PASS" if any(json.load(open(h)).get("verdict") == "PASS" for h in hits) else "FAIL")
EOF
)
    [ "$PROBE" != "PASS" ] && { say "ABORT: engine probe FAIL — refusing generation"; exit 4; }
    say "engine probe PASS"
  fi
  env LANDSCAPE_VARIANT=7b_v2 "$PY" "$GP/s30_serve_lane.py" --model $MODEL \
    --served-model "$HFID" --port $PORT --concurrency $K >> "$LOG" 2>&1
  rc=$?
  say "attempt $attempt client rc=$rc"
  cleanup; SERVER_PID=""
  [ $rc -eq 0 ] && exit 0
  sleep 60
done
say "ABORT: 30 attempts exhausted"
exit 1
