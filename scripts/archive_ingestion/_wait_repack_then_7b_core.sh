#!/usr/bin/env bash
# After the v5 repack: extract the core subsets on 7B (5090) so the content gate has embeddings.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
C=$R/v2_data/corrected_crops
G5090=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}')
while systemctl --user is-active --quiet v2-repack; do sleep 60; done
while systemctl --user is-active --quiet v2-finalize; do sleep 120; done   # backfill owns the 5090
echo "[waiter] repack + finalize idle @ $(date -Is); extracting core subsets on 7B"
DIRS=()
for d in "$C/flickr_core/native" "$C/commons_core/native"; do
  if [ -d "$d" ] && [ -n "$(ls -A "$d"/*.tar 2>/dev/null)" ]; then DIRS+=(--shard-dir "$d"); fi
done
[ ${#DIRS[@]} -eq 0 ] && { echo "[waiter] FATAL: no core tars"; exit 1; }
exec env CUDA_VISIBLE_DEVICES="$G5090" EXTRACT_NUM_WORKERS=4 \
  flock $R/training_data_v2_7b/.extract.lock \
  "$P" "$R/scripts/archive_ingestion/extract_7b_embeddings.py" --v2 --expansion \
  "${DIRS[@]}" --output-dir "$R/training_data_v2_7b" --compile --batch-size 48
