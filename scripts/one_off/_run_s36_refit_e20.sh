#!/usr/bin/env bash
# Region SAE Amendment 3 (user 2026-09-06 17:40): 20-epoch refit of the primary 8x8 config (3 seeds),
# seed-cos diag, re-score (old 2-epoch codes deleted first for space), panel, link, then s37 (reg. 3).
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s36_region_sae.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S36_TAG=e20
say(){ echo "[s36-e20 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){ [ -f /home/jubooz/landscape_signatures/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; best=""; bf=0; for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -gt "$bf" ] && { bf=$f; best=$g; }; done; [ "$bf" -ge 8000 ] && echo $best || echo ""; }
stage(){ # name, args...
  local name=$1; shift
  for attempt in $(seq 1 6); do
    G=$(gpu_pick); [ -n "$G" ] || { say "$name: no GPU with >= 8 GB free — waiting 300 s"; sleep 300; continue; }
    say "=== $name on GPU $G (attempt $attempt) ==="
    CUDA_VISIBLE_DEVICES=$G $PY s36_region_sae.py "$@" >>"$LOG" 2>&1; rc=$?; say "$name rc=$rc"
    [ $rc -eq 0 ] && return 0; sleep 120
  done; say "ABORT: $name never completed"; exit 4; }
say "=== battery ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py battery >>"$LOG" 2>&1 || { say "ABORT: battery FAIL"; exit 2; }
stage fit fit --primary-only --epochs 20
say "=== seed-cos diag (e20) ==="; (cd .. && S36_TAG=e20 $PY scripts/one_off/_s36_seed_cos_diag.py >>"$LOG" 2>&1) || say "seed-cos diag failed (non-fatal)"
# storage (user 2026-09-06 20:45 via the pipeline session): new bulk goes to the empty EXTERNAL_3 (932 GB, exFAT, USB SSD)
stage score score --root /media/jubooz/EXTERNAL_3/v2_patch_vitl
say "=== panel ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py panel >>"$LOG" 2>&1 || { say "ABORT: panel"; exit 5; }
say "=== link ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py link >>"$LOG" 2>&1 || { say "ABORT: link"; exit 6; }
OLD=/media/jubooz/DISK_1/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0
[ -d "$OLD" ] && { say "deleting the superseded 2-epoch codes $OLD ($(du -sh $OLD | cut -f1)) — Amendment 3, replaced by the e20 codes"; rm -rf "$OLD"; }
say "=== ALL DONE (e20) ==="
cd /home/jubooz/landscape_signatures
systemctl --user reset-failed s37-region-terms 2>/dev/null
systemd-run --user -p ManagedOOMPreference=avoid --unit s37-region-terms --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh && say "launched s37-region-terms (gate 40G)"
