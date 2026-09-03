#!/usr/bin/env bash
# One-time relief offload: move the apple corrected-crop tree (172 GB) to DISK_2,
# verify by exact file count + byte sum (never du), delete source only after verify,
# leave a symlink so every consumer path keeps working. Idempotent: re-runnable;
# no-op once the symlink is in place.
set -euo pipefail
SRC=/home/jubooz/landscape_signatures/v2_data/corrected_crops/apple
DST=/media/jubooz/DISK_2/v2_offload/apple
LOG=/home/jubooz/landscape_signatures/v2_data/logs/apple_offload.log
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T')] apple offload start"
if [ -L "$SRC" ]; then echo "already a symlink -> $(readlink "$SRC") ; nothing to do"; exit 0; fi
[ -d "$SRC" ] || { echo "FATAL: $SRC missing and not a symlink"; exit 1; }
mountpoint -q /media/jubooz/DISK_2 || { echo "FATAL: DISK_2 not mounted"; exit 1; }
mkdir -p "$DST"
rsync -a "$SRC/" "$DST/"
read -r NS BS <<<"$(find "$SRC" -type f -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')"
read -r ND BD <<<"$(find "$DST" -type f -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')"
echo "verify: src files=$NS bytes=$BS | dst files=$ND bytes=$BD"
if [ "$NS" != "$ND" ] || [ "$BS" != "$BD" ] || [ "$NS" = "0" ]; then
  echo "VERIFY FAILED - source NOT deleted, no symlink made"; exit 1
fi
rm -rf "$SRC"
ln -s "$DST" "$SRC"
echo "[$(date '+%F %T')] apple offload DONE - symlink in place, $(df -BG --output=avail / | tail -1 | tr -d ' ') free on root"
