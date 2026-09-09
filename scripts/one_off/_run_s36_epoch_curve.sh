#!/usr/bin/env bash
# Region SAE seed-agreement curve (user ruling 2026-09-07 ~01:00, DECISIONS §5): fit the primary 8x8 config at
# 5 and 10 epochs (3 seeds each; 2 and 20 exist) -> decoder-cos diag per budget; co-firing consensus follows the link.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s36_region_sae.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "[s36-curve $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){ [ -f /home/jubooz/landscape_signatures/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; best=""; bf=0; for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -gt "$bf" ] && { bf=$f; best=$g; }; done; [ "$bf" -ge 8000 ] && echo $best || echo ""; }
for E in 5 10; do
  for attempt in $(seq 1 6); do
    G=$(gpu_pick); [ -n "$G" ] || { say "e$E: no GPU with >= 8 GB free — waiting 300 s"; sleep 300; continue; }
    say "=== fit e$E on GPU $G (attempt $attempt) ==="
    S36_TAG=e$E CUDA_VISIBLE_DEVICES=$G $PY s36_region_sae.py fit --primary-only --epochs $E >>"$LOG" 2>&1; rc=$?; say "fit e$E rc=$rc"
    [ $rc -eq 0 ] && break; sleep 120
  done
  [ $rc -eq 0 ] || { say "ABORT: fit e$E never completed"; exit 4; }
  say "=== seed-cos diag (e$E) ==="; (cd .. && S36_TAG=e$E OMP_NUM_THREADS=8 $PY scripts/one_off/_s36_seed_cos_diag.py >>"v2_data/logs/s36_region_sae.log" 2>&1)   # the diag reads repo-root paths && say "diag e$E ok" || say "diag e$E failed"
done
say "=== CURVE DONE ==="
