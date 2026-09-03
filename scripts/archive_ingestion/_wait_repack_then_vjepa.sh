#!/usr/bin/env bash
# Wait for the subset repack to finish, then extract the CH-gated core subsets on the 4090.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
C=$R/v2_data/corrected_crops
while systemctl --user is-active --quiet v2-repack; do sleep 60; done
echo "[waiter] repack finished $(date -Is); launching vjepa2 core-subset extraction"
DIRS=()
for d in "$C/flickr_core/native" "$C/commons_core/native"; do
  if [ -d "$d" ] && [ -n "$(ls -A "$d"/*.tar 2>/dev/null)" ]; then DIRS+=(--shard-dir "$d"); fi
done
[ ${#DIRS[@]} -eq 0 ] && { echo "[waiter] FATAL: no core tars present"; exit 1; }
exec env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 VJEPA_WORKERS=8 \
  CUDA_VISIBLE_DEVICES=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310 \
  flock $R/training_data_v2_vjepa2/.extract.lock \
  "$P" "$R/scripts/archive_ingestion/extract_vjepa2_embeddings.py" --v2 --expansion \
  "${DIRS[@]}" --output-dir "$R/training_data_v2_vjepa2"
