#!/usr/bin/env bash
# Scene-backfill image extraction, run on its own (CPU) so the caption stages can be sequenced separately.
# Reads source tars from Data_1 / DISK_1 / DISK_2 (all healthy; none on EXTERNAL_3) and writes the 526,306 selected
# frames into the fd_atoms store, whose images link now resolves to the root NVMe (ext4). Same environment and the
# same s30 call as stage [1] of `_run_targeted_captions.sh`. The fs guard refuses to start if that link ever points
# at exFAT again. Resumable only in the sense that s30 re-extracts strictly by design (nothing on disk is trusted).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
source scripts/one_off/_fs_guard.sh
export CAPTION_STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
export CAPTION_SAMPLE=$CAPTION_STORE/sample.parquet
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/fd_extract.log
say(){ echo "[fd-extract $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
require_ext4 "$CAPTION_STORE/images" "fd_atoms images" | tee -a "$LOG"; [ "${PIPESTATUS[0]}" -eq 0 ] || { say "ABORT: fs guard"; exit 2; }
rm -f "$CAPTION_STORE/extract_report.json" "$CAPTION_STORE/images_manifest.parquet"
say "=== extracting $(python3 -c 'import pandas as pd;print(len(pd.read_parquet("'"$CAPTION_SAMPLE"'")))') sampled frames into $(readlink -f $CAPTION_STORE/images) ==="
( cd graph_pipeline && env CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" s30_extract_images.py ) >> "$LOG" 2>&1; rc=$?
[ $rc -eq 0 ] || { say "ABORT: s30 rc=$rc"; exit $rc; }
say "extract: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print({k:d[k] for k in ("sampled","on_disk","missing")})' "$CAPTION_STORE/extract_report.json")"
say "=== FD EXTRACTION DONE ==="
