#!/usr/bin/env bash
# Full certification of the ViT-L patch stream (prereg v2/patch_stream_prereg.md §6, arms A–F).
# Run ONLY after `vitl-patch-stream` logged "=== ALL DONE ===" (A2/B/D/C4 gates count on the
# COMPLETE stream; A1/C8 stay PENDING until the 7B fit-sample pass exists — re-run then).
# GPU arms: A2 (bridge forward on 55,971 caption frames), B/D text matrices. Launch via the gate:
#   systemd-run --user -p ManagedOOMPreference=avoid --unit certify-patch-stream \
#     --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash \
#     scripts/one_off/_gated_run.sh 30 certify-patch-stream /usr/bin/bash scripts/one_off/_run_certify_patch_stream.sh [ARMS]
set -u
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
S=scripts/archive_ingestion/certify_patch_stream.py
LOG=v2_data/logs/certify_patch_stream.log
ARMS=${1:-F,A2,B,D,E,A1,C4,C8}
NEED_MB=8000
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "[certify-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
pick_gpu() {
  while :; do
    local m0=999999 m1=999999 f0 f1 k
    for k in 1 2 3; do
      f0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' ')
      f1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 | tr -d ' ')
      [ "${f0:-0}" -lt "$m0" ] && m0=${f0:-0}; [ "${f1:-0}" -lt "$m1" ] && m1=${f1:-0}
      [ $k -lt 3 ] && sleep 20
    done
    if [ "$m1" -ge "$NEED_MB" ] && [ "$m1" -ge "$m0" ]; then echo 1; return; fi
    if [ "$m0" -ge "$NEED_MB" ]; then echo 0; return; fi
    if [ "$m1" -ge "$NEED_MB" ]; then echo 1; return; fi
    say "no GPU with >= ${NEED_MB} MiB stably free (min GPU0 ${m0} / GPU1 ${m1}) — waiting 120 s"; sleep 120
  done
}
say "=== lint + selftest ==="
$PY -m pyflakes $S >>"$LOG" 2>&1 || { say "ABORT: lint"; exit 2; }
CUDA_VISIBLE_DEVICES= $PY $S --selftest >>"$LOG" 2>&1 || { say "ABORT: selftest"; exit 2; }
if ! /usr/bin/grep -q "=== ALL DONE ===" v2_data/logs/vitl_patch_stream.log; then
  say "WARNING: stream has not logged ALL DONE — arms run, marker cannot be written"
fi
for attempt in $(seq 1 10); do
  G=$(pick_gpu); say "=== arms $ARMS attempt $attempt on GPU $G ==="
  CUDA_VISIBLE_DEVICES=$G $PY $S --arms "$ARMS" >>"$LOG" 2>&1; rc=$?; say "certify rc=$rc"
  [ $rc -eq 0 ] && { say "=== DONE ==="; tail -3 "$LOG"; exit 0; }
  sleep 180
done
say "ABORT: certification never completed"; exit 3
