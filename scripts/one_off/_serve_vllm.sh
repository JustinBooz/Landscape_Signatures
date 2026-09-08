#!/usr/bin/env bash
# _serve_vllm.sh <model_key> <gpu> <port> [log]
# Serve ONE registered caption family with vLLM (env vllm_serve, engine 0.27.1 —
# the build every PASS engine probe in v2_data/caption_campaign/probes/ refers
# to) with EXACTLY the arguments the 2026-08-14 campaign servers ran with
# (recorded in v2_data/logs/serve_<model>_server.log "non-default args").
# Foreground; the caller backgrounds it and kills the process group when the
# lane is done. Prints "HEALTHY" on stdout once /health answers.
set -u
MODEL_KEY=${1:?model key}; GPU=${2:?gpu}; PORT=${3:?port}; LOG=${4:-/home/jubooz/landscape_signatures/v2_data/logs/serve_${MODEL_KEY}_targeted.log}
case "$MODEL_KEY" in
  gemma4)  HF=google/gemma-4-12B-it;  REV=707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7; SEQS=12 ;;
  qwen35)  HF=Qwen/Qwen3.5-9B;        REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a; SEQS=8 ;;
  molmo2)  HF=allenai/Molmo2-O-7B;    REV=784410650d12be9bc086118fdefa32d2c3bced86; SEQS=4 ;;
  *) echo "unknown model key $MODEL_KEY (gemma4_26b needs both cards — pipeline-parallel — and is not served here)"; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export HF_HOME=/media/jubooz/EXTERNAL_4/hf_cache_main HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# The August servers ran with VLLM_USE_FLASHINFER_SAMPLER=0 ("FlashInfer top-p/top-k sampling disabled",
# serve_molmo2_server.log 08-14 21:52). Without it vLLM JIT-compiles the flashinfer sampling op, which fails in
# this env (no nvcc; with the pip cu13 nvcc the bundled cccl headers are incompatible) — 2026-09-08 22:56.
export VLLM_USE_FLASHINFER_SAMPLER=0
VLLM=/home/jubooz/anaconda3/envs/vllm_serve/bin/vllm
echo "[serve-$MODEL_KEY $(date '+%m-%d %H:%M:%S')] model=$HF rev=$REV gpu=$GPU port=$PORT" >> "$LOG"
# molmo2 needs its custom code and the campaign's FINAL server args (serve_molmo2_server.log 08-14 22:46 onward, the
# configuration every campaign caption + the engine probe were produced with): trust-remote-code, max_model_len 5120,
# enforce-eager, utilisation 0.93, 8192 batched tokens, 4 seqs. The first-attempt args I copied on 09-06 lacked all of this.
if [ "$MODEL_KEY" = molmo2 ]; then
  "$VLLM" serve "$HF" --revision "$REV" --trust-remote-code --dtype bfloat16 --max-model-len 5120 --enforce-eager \
    --gpu-memory-utilization 0.93 --max-num-batched-tokens 8192 --max-num-seqs "$SEQS" --port "$PORT" >> "$LOG" 2>&1 &
else
  "$VLLM" serve "$HF" --revision "$REV" --dtype bfloat16 --max-model-len 4096 \
    --gpu-memory-utilization 0.9 --max-num-seqs "$SEQS" --port "$PORT" >> "$LOG" 2>&1 &
fi
SP=$!
for i in $(seq 1 120); do
  sleep 10
  if curl -s -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "HEALTHY"; wait $SP; exit $?; fi
  kill -0 $SP 2>/dev/null || { echo "[serve-$MODEL_KEY] server died before healthy" >> "$LOG"; exit 3; }
done
echo "[serve-$MODEL_KEY] not healthy after 20 min — killing" >> "$LOG"; kill $SP 2>/dev/null; exit 4
