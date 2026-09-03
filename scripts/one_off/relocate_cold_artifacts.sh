#!/usr/bin/bash
# relocate_cold_artifacts.sh — move COMPLETED, not-currently-open bulk step
# outputs from root -> DISK_2 (ext4 NVMe, working-data home per storage
# policy), leaving symlinks so every consumer resolves unchanged.
# SAFETY: only files no running lane holds open (k=100 kNN + embeddings mmaps
# and everything under interrogation/ are EXCLUDED); rsync verify then swap.
set -u
DST=/media/jubooz/DISK_2/v2_cold_artifacts
LOG=/home/jubooz/landscape_signatures/v2_data/logs/relocate_cold.log
say() { echo "[reloc $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
GP=/home/jubooz/landscape_signatures/graph_pipeline
say "=== start ==="
for v in outputs_v2_7b outputs_v2_aim outputs_v2_vjepa2; do
  mkdir -p "$DST/$v"
  for f in "$GP/$v"/graph_symmetric_k100_*.npz "$GP/$v"/graph_snn_jaccard_k100_*.npz \
           "$GP/$v"/graph_mutual_*.npz "$GP/$v"/neighbors_k200_*.npy \
           "$GP/$v"/distances_k200_*.npy "$GP/$v"/neighbors_k50_*.npy \
           "$GP/$v"/distances_k50_*.npy; do
    [ -f "$f" ] || continue
    [ -L "$f" ] && continue                      # already a symlink
    if lsof -t "$f" >/dev/null 2>&1; then say "SKIP (open): $f"; continue; fi
    base=$(basename "$f")
    say "moving $v/$base ($(du -h "$f" | cut -f1))"
    if rsync -a --checksum "$f" "$DST/$v/$base"; then
      s1=$(stat -c%s "$f"); s2=$(stat -c%s "$DST/$v/$base")
      if [ "$s1" = "$s2" ]; then
        rm "$f" && ln -s "$DST/$v/$base" "$f"
        say "OK $v/$base"
      else
        say "SIZE MISMATCH $v/$base — source kept"; rm -f "$DST/$v/$base"
      fi
    else
      say "RSYNC FAILED $v/$base — source kept"
    fi
  done
done
say "=== done; root free now: $(df -h / | awk 'NR==2{print $4}') ==="
