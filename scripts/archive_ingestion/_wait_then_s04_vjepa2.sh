#!/usr/bin/env bash
# Start s04 kNN (vjepa2_v2, native1664) on the 5090 the moment the 7B run releases it.
#
# Why vjepa2 gets the freed 5090 rather than AIM being migrated there: the shard count
# is set by d, and vjepa2 is 1664-d, so its fp32 index is ~110 GB => only ~7 shards at
# the default 16 GB, against AIM's 25 at 4096-d. Putting the cheap job on the fast card
# finishes a whole backbone in ~8 h instead of migrating a job whose checkpoint is keyed
# to n_shards (a different shard size would invalidate it and re-pay everything).
#
# Gates on the DEVICE being free, never on another unit's lifetime — a unit can sit
# parked on the other GPU and idle this one for hours (the 2026-08-04 lesson).
# S04_MMAP_ACCUM=1 because best_sim/best_idx are sized by n and kmax, NOT by d: vjepa2's
# accumulators are the same ~40 GB as the others, and AIM is already holding a set.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-20}
G=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}')
[ -z "$G" ] && { echo "[s04-vjepa2] no 5090 found — refusing to guess a device"; exit 1; }

MM=$R/graph_pipeline/outputs_v2_vjepa2/embeddings_normed_shape.json
if ! /usr/bin/grep -q '"complete": *true' "$MM" 2>/dev/null; then
  echo "[s04-vjepa2] REFUSING: $MM missing or memmap incomplete"; exit 1
fi

while :; do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  gpu_busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -c "$G")
  if [ "$gpu_busy" -eq 0 ] && [ "$avail" -ge "$MIN_FREE_GB" ]; then break; fi
  echo "[s04-vjepa2] waiting @ $(date -Is): 5090_procs=$gpu_busy avail=${avail}G"
  sleep 300
done

echo "[s04-vjepa2] launching @ $(date -Is): vjepa2_v2 native1664 on 5090 ($G)"
cd "$R/graph_pipeline"
exec env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 CUDA_VISIBLE_DEVICES="$G" \
  S04_MMAP_ACCUM=1 \
  "$P" run_pipeline.py --only 4
