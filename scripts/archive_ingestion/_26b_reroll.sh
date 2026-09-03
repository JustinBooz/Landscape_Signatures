#!/usr/bin/bash
# 26B refusal re-roll (amendment_2026_08_15_refusal_reroll extended to the 26B
# lane): serve the 26B pooled (PP=2, same registered config as the lane), run
# s30_refusal_retry for the 1,199 flagged frames, re-run the readout, stop.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/26b_reroll.log
say() { echo "[26b-reroll $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "start"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 \
  VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PP_LAYER_PARTITION="17,13" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/jubooz/anaconda3/envs/vllm_serve/bin/vllm serve google/gemma-4-26B-A4B-it \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --dtype bfloat16 \
  --pipeline-parallel-size 2 --port 8794 --max-model-len 3072 \
  --max-num-seqs 8 --max-num-batched-tokens 2560 --cpu-offload-gb 3 \
  --gpu-memory-utilization 0.92 --enforce-eager \
  >> $R/v2_data/logs/serve_gemma4_26b_server.log 2>&1 &
SPID=$!
trap '[ -n "$SPID" ] && kill $SPID 2>/dev/null' EXIT
ok=0
for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8794/health >/dev/null 2>&1 && { ok=1; break; }
  kill -0 $SPID 2>/dev/null || break
  sleep 10
done
[ $ok -ne 1 ] && { say "ABORT: server never healthy"; exit 1; }
say "server healthy — re-rolling"
( cd $GP && env LANDSCAPE_VARIANT=7b_v2 \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python s30_refusal_retry.py \
    --model gemma4_26b --served-model google/gemma-4-26B-A4B-it --port 8794 \
    >> "$LOG" 2>&1 )
rc=$?
say "retry rc=$rc"
kill $SPID 2>/dev/null; SPID=""
sleep 15
( cd $GP && env LANDSCAPE_VARIANT=7b_v2 \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python s30_refusal_readout.py \
    >> "$LOG" 2>&1 )
say "readout rerun rc=$?"
say "done"
