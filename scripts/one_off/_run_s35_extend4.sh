#!/usr/bin/env bash
# 4x4 ceiling extension (K(0.8) hit max_k 64 in both variants, 2026-09-05 00:19/01:35): re-derive the
# 4x4 lattice at max_k 128 so the K curve is uncensored (user ruling: K is a CURVE), then re-score the
# 4x4 memmaps. Runs AFTER the post-fix chain's score stage (it reads lattice4 axes). Gate 70G.
set -u; cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s35_region_axes.log
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_DEVICE_ORDER=PCI_BUS_ID
say(){ echo "[s35-extend4 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){ [ -f ../v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -ge 8000 ] && { echo $g; return; }; done; echo ""; }
until /usr/bin/grep -q "REGION_AXES_DONE.marker written" "$LOG"; do sleep 300; done     # score of the corrected chain finished
for attempt in $(seq 1 300); do G=$(gpu_pick); [ -n "$G" ] && break; say "no GPU with >= 8 GB — waiting 120 s"; sleep 120; done
say "=== derive --lattices 4 --max-k 128 (GPU $G) ==="
S35_GPU=1 CUDA_VISIBLE_DEVICES=$G $PY s35_region_axes.py derive --lattices 4 --max-k 128 --ranks 64 128 256 >>"$LOG" 2>&1 || { say "ABORT: derive"; exit 4; }
say "=== score --lattices 4 ==="
CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py score --lattices 4 >>"$LOG" 2>&1 || { say "ABORT: score4"; exit 5; }
say "=== EXTENSION DONE ==="
