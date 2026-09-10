#!/usr/bin/env bash
# Region SAE Amendment 4 (user 2026-09-09 'Extend to 40 epochs'); was Amendment 3 (user 2026-09-06 17:40): 20-epoch refit of the primary 8x8 config (3 seeds), seed-cos diag,
# re-score to EXTERNAL_3 (user 20:45: empty drives first, no space-driven deletions), panel, link, then s37 (reg. 3).
# seed-cos diag, re-score (old 2-epoch codes deleted first for space), panel, link, then s37 (reg. 3).
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s36_region_sae.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S36_TAG=e40
# 2026-09-10: the link stage's permutation null forks SAE_NULL_JOBS workers, each holding a copy of the
# (3.2M x 32768) x (3.2M x 16384) correlation working set — 8 workers oomd-killed the chain at 16:17.
export SAE_NULL_JOBS=${SAE_NULL_JOBS:-3}
say(){ echo "[s36-e40 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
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
if [ -f "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s2_e40/summary.json" ]; then say "fits already complete — skipping"; else stage fit fit --primary-only --epochs 40; fi
say "=== seed-cos diag (e40) ==="; (cd .. && S36_TAG=e40 $PY scripts/one_off/_s36_seed_cos_diag.py >>"$LOG" 2>&1) || say "seed-cos diag failed (non-fatal)"
# storage (user 2026-09-06 20:45 via the pipeline session): new bulk goes to the empty EXTERNAL_3 (932 GB, exFAT, USB SSD)
if python3 -c "import json,sys; sys.exit(0 if json.load(open('outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_e40/score_meta.json')).get('complete') else 1)" 2>/dev/null; then say "corpus codes already complete — skipping score"; else stage score score --root /media/jubooz/EXTERNAL_3/v2_patch_vitl; fi
say "=== panel ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py panel >>"$LOG" 2>&1 || { say "ABORT: panel"; exit 5; }
say "=== link ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py link >>"$LOG" 2>&1 || { say "ABORT: link"; exit 6; }
say "=== ALL DONE (e40) ==="
cd /home/jubooz/landscape_signatures
say "=== consensus atoms (e40) ==="
S36_TAG=e40 /usr/bin/bash scripts/one_off/_run_s36_consensus.sh || say "consensus failed (non-fatal, rerunnable)"
systemctl --user reset-failed s37-region-terms 2>/dev/null
systemd-run --user -p ManagedOOMPreference=avoid --unit s37-region-terms --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh && say "launched s37-region-terms (gate 40G)"
