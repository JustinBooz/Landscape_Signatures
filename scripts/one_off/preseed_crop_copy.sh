#!/usr/bin/env bash
# Pre-seed the crop offload's COPIES for lanes the sequential driver has not reached.
# Copying to DISK_2 is non-disruptive (root untouched, no swap, no delete); the offload unit's
# own rsync will then find each lane already present, verify fast, and only do the swap when the
# extractors go idle. Exists because the driver serializes copy->swap PER LANE, so one blocked
# swap (waiting on AIM) stalls ALL remaining copying — hours of idle IO.
set -u
R=/home/jubooz/landscape_signatures
SRC=$R/v2_data/corrected_crops
DST=/media/jubooz/DISK_2/v2_offload/corrected_crops
for lane in google mapillary_pano_ch mapillary_sequence flickr_core commons_core mapillary_pano; do
  s="$SRC/$lane"
  [ -L "$s" ] && { echo "  $lane: already symlinked — skip"; continue; }
  [ -d "$s" ] || { echo "  $lane: absent — skip"; continue; }
  echo "[$(date -Is)] pre-seeding $lane ($(du -sh "$s" 2>/dev/null | cut -f1))"
  mkdir -p "$DST/$lane"
  rsync -a "$s/" "$DST/$lane/" && echo "  $lane: copied"
done
echo "[$(date -Is)] PRESEED DONE (no swaps performed — the offload unit owns those)"
