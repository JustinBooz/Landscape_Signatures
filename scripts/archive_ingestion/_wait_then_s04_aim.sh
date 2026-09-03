#!/usr/bin/env bash
# Start s04 kNN (aim_v2, native4096) on the 4090 — the second GPU's share of the
# geometry phase, so both devices work while the 7B kNN runs on the 5090.
#
# Two gates, both necessary:
#   1. RAM. A sharded kNN's accumulators cover every row (n*kmax*4 + n*kmax*8 =
#      ~40 GB at n=16.6M, kmax=200; measured RSS 47.9 GB in-RAM). The 7B run holds
#      one such pair, and a first attempt to run a second one alongside it was
#      OOM-KILLED (2026-08-04) even with ManagedOOMPreference=avoid. This lane now
#      sets S04_MMAP_ACCUM=1, which backs the accumulators with the checkpoint
#      files: their pages become reclaimable page cache instead of anonymous RSS,
#      so the real requirement drops to faiss + query batches. Equivalence to the
#      in-RAM path (and exact resume after a mid-run abort) is asserted by
#      graph_pipeline/tests/test_s04_mmap_accum.py. The gate is kept, lower, so
#      this still cannot start while a manifest build is resident — that
#      combination is what killed the vjepa2 manifest with std::length_error.
#   2. VRAM. The 4090 has 24 GB, not 32, so the shard/scratch budget is lowered
#      via S04_MAX_SHARD_GB / S04_VRAM_BUDGET_GB: an 11 GB fp32 index + ~4 GB
#      search scratch + faiss's own ~6.5 GB pool overhead lands near 21.5 GB.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-20}
G=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/4090/{print $1; exit}')
[ -z "$G" ] && { echo "[s04-aim] no 4090 found — refusing to guess a device"; exit 1; }

# Gate 1: no manifest build resident, and enough free RAM for a second kNN.
while :; do
  busy=""
  for u in v2-man-vjepa2_v2 v2-man-aim_v2 v2-s02-aim; do
    systemctl --user is-active --quiet "$u" && busy="$busy $u"
  done
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ -z "$busy" ] && [ "$avail" -ge "$MIN_FREE_GB" ]; then break; fi
  echo "[s04-aim] waiting @ $(date -Is): avail=${avail}G (need ${MIN_FREE_GB}G) busy=${busy:-none}"
  sleep 300
done

# Gate 2: the 4090 itself must be free (device-level, never another unit's lifetime).
while nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$G"; do
  echo "[s04-aim] 4090 busy @ $(date -Is)"; sleep 300
done

echo "[s04-aim] launching @ $(date -Is): aim_v2 native4096 on 4090 ($G)"
cd "$R/graph_pipeline"
exec env LANDSCAPE_VARIANT=aim_v2 REDUCTION_TAG=native4096 CUDA_VISIBLE_DEVICES="$G" \
  S04_MAX_SHARD_GB=11 S04_VRAM_BUDGET_GB=15 S04_MMAP_ACCUM=1 \
  "$P" run_pipeline.py --only 4
