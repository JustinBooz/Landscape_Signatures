#!/usr/bin/bash
# Move COLD bulk artifacts off root to DISK_1 (694G free, ext4 NVMe) with
# symlinks left behind. Only files no running lane holds open; rsync-verify
# then swap. The machine has six mounted disks — root should not be the
# default home for 650 GB of derived arrays.
set -u
DST=/media/jubooz/DISK_1/landscape_signatures_v2_offload/cold
LOG=/home/jubooz/landscape_signatures/v2_data/logs/offload_cold.log
GP=/home/jubooz/landscape_signatures/graph_pipeline
say() { echo "[offload $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== start (root free before: $(df -h / | awk 'NR==2{print $4}')) ==="
for v in outputs_v2_7b outputs_v2_aim outputs_v2_vjepa2; do
  mkdir -p "$DST/$v"
  for f in "$GP/$v"/neighbors_k100_*.npy "$GP/$v"/distances_k100_*.npy \
           "$GP/$v"/neighbors_k10_*.npy "$GP/$v"/distances_k10_*.npy \
           "$GP/$v"/neighbors_k25_*.npy "$GP/$v"/distances_k25_*.npy \
           "$GP/$v"/graph_*.npz; do
    [ -f "$f" ] || continue
    [ -L "$f" ] && continue
    if lsof -t "$f" >/dev/null 2>&1; then say "SKIP open: $(basename $f)"; continue; fi
    b=$(basename "$f")
    if rsync -a --checksum "$f" "$DST/$v/$b"; then
      if [ "$(stat -c%s "$f")" = "$(stat -c%s "$DST/$v/$b")" ]; then
        rm "$f" && ln -s "$DST/$v/$b" "$f" && say "moved $v/$b"
      else
        say "SIZE MISMATCH $v/$b — kept source"; rm -f "$DST/$v/$b"
      fi
    else
      say "RSYNC FAIL $v/$b — kept source"
    fi
  done
done
say "=== done (root free now: $(df -h / | awk 'NR==2{print $4}')) ==="
