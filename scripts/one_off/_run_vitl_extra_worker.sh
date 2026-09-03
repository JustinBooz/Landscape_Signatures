#!/usr/bin/bash
# Extra ViT-L patch-stream worker (user 2026-09-02 19:20: "finish as soon as possible; take all
# space on both GPUs"). Cooperates with the running unit through per-shard claims + the locked
# index. Usage: _run_vitl_extra_worker.sh <GPU> <TAG> [batch]
set -u
R=/home/jubooz/landscape_signatures; S=$R/scripts/archive_ingestion/extract_vitl_patch_stream.py
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; L=$R/v2_data/logs/vitl_patch_stream.log
G=$1; TAG=$2; B=${3:-32}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R"
say(){ echo "[vitl-run $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
fails=0
while [ $fails -lt 20 ]; do
  say "=== $TAG run on GPU $G (batch $B) ==="
  "$PY" "$S" run --batch $B --workers 5 --worker-tag $TAG >> "$L" 2>&1; rc=$?; say "$TAG run rc=$rc"
  case $rc in 0|76) exit 0;; esac
  fails=$((fails+1)); sleep 180
done
say "$TAG: gave up"; exit 1
