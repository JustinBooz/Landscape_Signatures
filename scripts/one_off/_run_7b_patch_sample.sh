#!/usr/bin/env bash
# 7B fit-sample 8x8 patch pass (prereg v2/patch_stream_prereg.md §4; certification arms A1/C8).
# Consumes the `jpeg` bytes in the ViT-L sample sidecars — no tar re-scan. GPU 0 only
# (bf16 weights ~13.4 GB + activations). Launch through the gated queue:
#   systemd-run --user -p ManagedOOMPreference=avoid --unit 7b-patch-sample \
#     --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash \
#     scripts/one_off/_gated_run.sh 24 7b-patch-sample /usr/bin/bash scripts/one_off/_run_7b_patch_sample.sh
# Prereq: `vitl-patch-stream` finished (=== ALL DONE ===) and GPU 0 has >= NEED_MB free.
set -u
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
S=scripts/archive_ingestion/extract_7b_patch_sample.py
LOG=v2_data/logs/7b_patch_sample.log
NEED_MB=20000
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "[7b-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free0(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' '; }

log "=== selftest (CPU) ==="
CUDA_VISIBLE_DEVICES= $PY $S selftest >>"$LOG" 2>&1; rc=$?; log "selftest rc=$rc"
[ $rc -eq 0 ] || { log "ABORT: selftest failed"; exit 2; }

for attempt in $(seq 1 30); do
  m1=$(free0); sleep 20; m2=$(free0); sleep 20; m3=$(free0)
  m=$(printf '%s\n' "$m1" "$m2" "$m3" | sort -n | head -1)
  if [ "$m" -lt "$NEED_MB" ]; then log "GPU 0 min free ${m} MiB < ${NEED_MB} (attempt $attempt); sleep 300"; sleep 300; continue; fi
  log "=== run attempt $attempt (GPU 0 min free ${m} MiB) ==="
  $PY $S run --batch 16 >>"$LOG" 2>&1; rc=$?; log "run rc=$rc"
  [ $rc -eq 0 ] && { log "=== ALL DONE ==="; exit 0; }
  sleep 180
done
log "ABORT: run never completed"; exit 3
