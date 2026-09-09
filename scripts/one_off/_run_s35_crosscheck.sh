#!/usr/bin/env bash
# s35 7B two-view cross-check (reported-only; RAM-heavy: 12.8M x 4096 fp16 memmap + rank-256 whitening). Gate >= 95G.
set -u; cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s35_region_axes.log
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_DEVICE_ORDER=PCI_BUS_ID
gpu_pick(){ [ -f ../v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; best=""; bestf=0; for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -ge 8000 ] && [ "${f:-0}" -gt "$bestf" ] && { best=$g; bestf=$f; }; done; echo "$best"; }
for attempt in $(seq 1 300); do G=$(gpu_pick); [ -n "$G" ] && break; sleep 120; done
echo "[s35-crosscheck $(date '+%m-%d %H:%M:%S')] start on GPU $G" >> "$LOG"
S35_GPU=1 CUDA_VISIBLE_DEVICES=$G $PY s35_region_axes.py crosscheck --max-k 128 --blocks-frac ${BLOCKS_FRAC:-0.5} --max-rank ${MAX_RANK:-128} >> "$LOG" 2>&1; rc=$?
echo "[s35-crosscheck $(date '+%m-%d %H:%M:%S')] rc=$rc" >> "$LOG"; exit $rc
