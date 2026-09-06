#!/usr/bin/env bash
# 7B fit-sample 8x8 patch pass (prereg v2/patch_stream_prereg.md §4; certification arms A1/C8).
# Consumes the `jpeg` bytes in the ViT-L sample sidecars — no tar re-scan.
# Usage: _run_7b_patch_sample.sh <GPU> <PART|""> [batch]   (user 2026-09-04: both cards —
#   GPU 0 takes parts "0,1/3", GPU 1 takes "2/3" at batch 8; lock-safe shared index)
set -u
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
S=scripts/archive_ingestion/extract_7b_patch_sample.py
G=${1:-0}; PART=${2:-}; B=${3:-16}; REV=${4:-}
LOG=v2_data/logs/7b_patch_sample_g$G.log
[ "$G" = "0" ] && NEED_MB=20000 || NEED_MB=18500
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "[7b-run-g$G $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
freeg(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | tr -d ' '; }
log "=== selftest (CPU) ==="
CUDA_VISIBLE_DEVICES= $PY $S selftest >>"$LOG" 2>&1; rc=$?; log "selftest rc=$rc"
[ $rc -eq 0 ] || { log "ABORT: selftest failed"; exit 2; }
PARGS=(); [ -n "$PART" ] && PARGS=(--part "$PART"); [ "$REV" = "reverse" ] && PARGS+=(--reverse)
for attempt in $(seq 1 40); do
  m1=$(freeg); sleep 20; m2=$(freeg); sleep 20; m3=$(freeg)
  m=$(printf '%s\n' "$m1" "$m2" "$m3" | sort -n | head -1)
  if [ "$m" -lt "$NEED_MB" ]; then log "GPU $G min free ${m} MiB < ${NEED_MB} (attempt $attempt); sleep 300"; sleep 300; continue; fi
  log "=== run attempt $attempt (GPU $G min free ${m} MiB, part '${PART}', batch $B) ==="
  $PY $S run --batch $B "${PARGS[@]}" >>"$LOG" 2>&1; rc=$?; log "run rc=$rc"
  [ $rc -eq 0 ] && { log "=== ALL DONE ==="; exit 0; }
  sleep 180
done
log "ABORT: run never completed"; exit 3
