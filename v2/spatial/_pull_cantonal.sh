#!/usr/bin/bash
# Pull the finished cantonal LiDAR tiles off Euler scratch before the 15-day purge (user ruling 2026-09-10 §3).
# Capacity forces a split: Aargau is 629 GB, DISK_3 has 452 GB free and EXTERNAL_3 406 GB, so tiles fill DISK_3
# to a floor and then continue on EXTERNAL_3; `roots.csv` records which root holds each tile so the loader can
# find it. Per-tile rsync (resumable, --partial); nothing is deleted on Euler.
set -uo pipefail
SRC=jubooz@euler.ethz.ch:/cluster/scratch/jubooz/spatial/cantonal/ag_lidar2024
A=/media/jubooz/DISK_3/v2_spatial/cantonal/ag_lidar2024
B=/media/jubooz/EXTERNAL_3/v2_spatial/cantonal/ag_lidar2024
LOG=/home/jubooz/landscape_signatures/v2_data/logs/pull_cantonal.log
MAP=/home/jubooz/landscape_signatures/v2/spatial/euler/out/ag_tile_roots.csv
FLOOR_GB=${FLOOR_GB:-30}
mkdir -p "$A" "$B"; [ -f "$MAP" ] || echo "tile,root" > "$MAP"
say(){ echo "[pull-cantonal $(date '+%F %T')] $*" | tee -a "$LOG"; }
tiles=$(ssh -o ConnectTimeout=30 jubooz@euler.ethz.ch "ls -d /cluster/scratch/jubooz/spatial/cantonal/ag_lidar2024/[0-9]*-[0-9]* 2>/dev/null | xargs -n1 basename")
n=$(echo "$tiles" | wc -l); say "START $n tiles"
i=0
for t in $tiles; do
  i=$((i+1))
  /usr/bin/grep -q "^$t," "$MAP" && continue
  free=$(df --output=avail -BG "$A" | tail -1 | tr -dc 0-9)
  if [ "$free" -gt "$FLOOR_GB" ]; then dst="$A"; root=DISK_3; else dst="$B"; root=EXTERNAL_3; fi
  freeb=$(df --output=avail -BG "$dst" | tail -1 | tr -dc 0-9)
  if [ "$freeb" -le "$FLOOR_GB" ]; then say "STOP: both roots below ${FLOOR_GB}G at tile $t ($i/$n)"; exit 3; fi
  rsync -a --partial --timeout=120 "$SRC/$t" "$dst/" >> "$LOG" 2>&1 && echo "$t,$root" >> "$MAP" || say "tile $t FAILED"
  [ $((i % 50)) -eq 0 ] && say "$i/$n tiles ($(wc -l < "$MAP") mapped)"
done
say "DONE $(wc -l < "$MAP") tiles mapped; DISK_3 $(df -h "$A" | tail -1 | awk '{print $4}') free, EXTERNAL_3 $(df -h "$B" | tail -1 | awk '{print $4}') free"
