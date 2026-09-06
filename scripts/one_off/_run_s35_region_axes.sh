#!/usr/bin/env bash
# Region-axis discovery (prereg v2/region_axis_discovery_prereg.md, REGISTERED 2026-09-02 17:15).
# battery -> gather -> derive -> crosscheck -> score. dinotxt env, CPU + the permutation null on a
# GPU when one has >= 8 GB free (S35_GPU=1; identical statistic, battery-certified).
# PREREQ: outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker (gather refuses otherwise) and the 7B
# fit-sample pass (else the cross-check is skipped, recorded). Launch through the gate:
#   systemd-run --user -p ManagedOOMPreference=avoid --unit s35-region-axes \
#     --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash \
#     scripts/one_off/_gated_run.sh 60 s35-region-axes /usr/bin/bash scripts/one_off/_run_s35_region_axes.sh
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
LOG=../v2_data/logs/s35_region_axes.log
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_DEVICE_ORDER=PCI_BUS_ID
say(){ echo "[s35-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){  # a GPU with >= 8 GB free, else none (CPU null); GPU 1 only with the flag file
  [ -f /home/jubooz/landscape_signatures/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"
  for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' ')
    [ "${f:-0}" -ge 8000 ] && { echo $g; return; }; done; echo ""; }
[ -f outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker ] || { say "ABORT: PATCH_STREAM_CERTIFIED.marker missing"; exit 2; }
say "=== battery ==="; CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py battery >>"$LOG" 2>&1 || { say "ABORT: battery FAIL"; exit 2; }
say "=== gather ===";  CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py gather  >>"$LOG" 2>&1 || { say "ABORT: gather rc=$?"; exit 3; }
# derive: the deflated null on 3.2M rows needs the GPU (CPU ≈ days) — WAIT for a card, never fall back
for attempt in $(seq 1 200); do G=$(gpu_pick); [ -n "$G" ] && break; say "derive: no GPU with >= 8 GB free — waiting 120 s"; sleep 120; done
[ -n "$G" ] || { say "ABORT: no GPU became free for derive"; exit 4; }
say "=== derive (GPU null on '$G') ==="
S35_GPU=1 CUDA_VISIBLE_DEVICES=$G $PY s35_region_axes.py derive >>"$LOG" 2>&1; rc=$?
[ $rc -eq 0 ] || { say "ABORT: derive rc=$rc"; exit 4; }
if [ -f outputs_v2_vitl/patch_sample_7b_index.json ]; then
  G=$(gpu_pick); say "=== crosscheck 7B two-view (GPU null on '${G:-none}') ==="
  if [ -n "$G" ]; then S35_GPU=1 CUDA_VISIBLE_DEVICES=$G $PY s35_region_axes.py crosscheck >>"$LOG" 2>&1; rc=$?
  else CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py crosscheck >>"$LOG" 2>&1; rc=$?; fi
  [ $rc -eq 0 ] || say "WARNING: crosscheck rc=$rc (reported-only stage; continuing)"
else say "crosscheck skipped: no 7B fit-sample pass on disk"; fi
say "=== score (corpus-wide) ==="; CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py score >>"$LOG" 2>&1 || { say "ABORT: score rc=$?"; exit 5; }
say "=== ALL DONE ==="; tail -2 "$LOG"
