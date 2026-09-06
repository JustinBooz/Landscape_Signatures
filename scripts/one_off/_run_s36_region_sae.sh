#!/usr/bin/env bash
# Region SAEs (prereg v2/region_sae_prereg.md, REGISTERED 2026-09-02 19:20 + Amendments 1-2).
# battery -> fit (grid, GPU) -> score (corpus, GPU) -> panel -> link. dinotxt env. PREREQ:
# PATCH_STREAM_CERTIFIED.marker + reg-1 gather (region_axes/gather). Launch through the gate (40G).
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s36_region_sae.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SAE_NULL_JOBS=6
say(){ echo "[s36-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){ [ -f /home/jubooz/landscape_signatures/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -ge 12000 ] && { echo $g; return; }; done; echo ""; }
[ -f outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker ] || { say "ABORT: PATCH_STREAM_CERTIFIED.marker missing"; exit 2; }
[ -f outputs_v2_vitl/region_axes/gather/gather_meta.json ] || { say "ABORT: reg-1 gather missing (run s35 first)"; exit 2; }
say "=== battery ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py battery >>"$LOG" 2>&1 || { say "ABORT: battery FAIL"; exit 2; }
for stage in fit score; do
  for attempt in $(seq 1 20); do
    G=$(gpu_pick); [ -n "$G" ] || { say "$stage: no GPU with >= 12 GB free — waiting 300 s"; sleep 300; continue; }
    say "=== $stage on GPU $G (attempt $attempt) ==="
    EXTRA=""; [ "$stage" = "score" ] && EXTRA="--root /media/jubooz/DISK_1/v2_patch_vitl"   # user ruling 2026-09-05: codes on DISK_1
    CUDA_VISIBLE_DEVICES=$G $PY s36_region_sae.py $stage --device cuda $EXTRA >>"$LOG" 2>&1; rc=$?; say "$stage rc=$rc"
    [ $rc -eq 0 ] && break; sleep 300
  done
  [ $rc -eq 0 ] || { say "ABORT: $stage never completed"; exit 3; }
done
say "=== panel ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py panel >>"$LOG" 2>&1 || { say "ABORT: panel"; exit 4; }
say "=== link ===";  CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py link  >>"$LOG" 2>&1 || { say "ABORT: link"; exit 5; }
say "=== ALL DONE ==="; tail -2 "$LOG"
