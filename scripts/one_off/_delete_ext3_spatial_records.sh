#!/usr/bin/env bash
# Delete the spatial leg's W4 pass-0 records on EXTERNAL_3 (exFAT) — user 2026-09-21 22:1x: "1. Delete them" (the 41 GB
# records, ~77k files in one directory). exFAT has no directory index and a directory scan of ~500k files once wedged
# this drive (audit F27), so: read the listing ONCE in on-disk order (ls -f), delete in batches of 1,000 in that order
# (the driver's lookup hint makes sequential unlinks cheap), log every batch with its time, and STOP with a WARNING if a
# batch takes longer than 10 minutes. Then the small plan files and the empty directories. Never edit while running.
set -u
R=/media/jubooz/EXTERNAL_3/v2_spatial/records; D=$R/level_W4
L=/home/jubooz/landscape_signatures/v2_data/logs/spatial_delete.log
T=/home/jubooz/landscape_signatures/v2_data/logs/.ext3_w4_list
say(){ echo "[ext3-records $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
[ "$(df -T "$R" | tail -1 | awk '{print $2}')" = exfat ] || { say "ABORT: $R is not the exFAT EXTERNAL_3"; exit 2; }
say "=== start: $D (exFAT) ==="
if [ -d "$D" ]; then
  t0=$(date +%s); (cd "$D" && ls -f -A) > "$T"; n=$(wc -l < "$T"); say "listing read in $(( $(date +%s) - t0 )) s: $n entries"
  split -l 1000 -d -a 4 "$T" "$T.b."
  i=0; for b in "$T".b.*; do
    i=$((i + 1)); tb=$(date +%s)
    (cd "$D" && xargs -a "$b" -d '\n' rm -f --) || say "WARNING: rm reported errors in batch $i"
    dt=$(( $(date +%s) - tb )); rm -f "$b"
    [ $((i % 10)) -eq 1 ] || [ $dt -gt 60 ] && say "batch $i: $dt s (entries left in the directory listing file: $(( n - i * 1000 > 0 ? n - i * 1000 : 0 )))"
    if [ $dt -gt 600 ]; then say "WARNING: batch $i took $dt s (> 600 s) — STOPPING to protect the exFAT driver; resume later"; exit 3; fi
  done
  rmdir "$D" 2>/dev/null && say "level_W4 removed" || say "WARNING: level_W4 not empty after the batches ($(ls -f -A "$D" | wc -l) left)"
fi
for f in cell_order.parquet cost_plan.csv window_order_W1.parquet window_order_W2.parquet window_order_W3.parquet window_order_W4.parquet; do
  [ -f "$R/$f" ] && rm -f -- "$R/$f"
done
rmdir "$R" 2>/dev/null && rmdir /media/jubooz/EXTERNAL_3/v2_spatial 2>/dev/null && say "records and v2_spatial removed from EXTERNAL_3"
rm -f "$T"
say "=== END rc=0; EXTERNAL_3 avail $(df -B1G /media/jubooz/EXTERNAL_3 | tail -1 | awk '{print $4}')G ==="
