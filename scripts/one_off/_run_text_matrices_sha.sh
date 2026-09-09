#!/usr/bin/env bash
# Rebuild BOTH DINO.txt text matrices for the current (deterministic, sha-stamped) vocabulary — F17 fix, 2026-09-06.
set -u; cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s37_region_terms.log
export OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "[text-matrices $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){ best=""; bf=0; for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -gt "$bf" ] && { bf=$f; best=$g; }; done; [ "$bf" -ge 6000 ] && echo $best || echo ""; }
for attempt in $(seq 1 8); do
  G=$(gpu_pick); [ -n "$G" ] || { say "no GPU with >= 6 GB free — waiting 300 s"; sleep 300; continue; }
  say "=== text-matrices on GPU $G (attempt $attempt) ==="
  CUDA_VISIBLE_DEVICES=$G $PY s37_region_terms.py text-matrices --device cuda >>"$LOG" 2>&1; rc=$?; say "rc=$rc"
  [ $rc -eq 0 ] && exit 0; sleep 120
done; say "ABORT: text matrices never built"; exit 4
