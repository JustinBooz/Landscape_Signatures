#!/usr/bin/env bash
# CPU-only certification arms (D, E, C4 need no GPU: text matrices are cached; E/C4 are numpy).
set -u; cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; S=scripts/archive_ingestion/certify_patch_stream.py; LOG=v2_data/logs/certify_patch_stream.log
ARMS=${1:-D,E,C4}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
echo "[certify-run $(date '+%m-%d %H:%M:%S')] === CPU arms $ARMS ===" >> "$LOG"
$PY $S --arms "$ARMS" >> "$LOG" 2>&1; rc=$?; echo "[certify-run $(date '+%m-%d %H:%M:%S')] CPU arms $ARMS rc=$rc" >> "$LOG"; exit $rc
