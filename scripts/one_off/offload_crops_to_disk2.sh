#!/usr/bin/env bash
# Offload the v2 crop tars from root -> DISK_2, symlinking back (the apple pattern).
#
# WHY: root has ~281 GB free and the analysis phase needs ~460 GB (AIM memmap 136 + vjepa2 55
# + kNN ~70 + graphs ~200). corrected_crops is 849 GB of tars that NO analysis step reads —
# they are needed only for manifest rebuilds (tar meta = identity payload) and re-extraction.
#
# SAFETY: copy first (never disruptive), verify by file count + byte sum (never du), and only
# then swap dir -> symlink. The swap WAITS for any extractor still reading that dir, because a
# running pass holds paths open; open handles survive a swap but a NEW open during the
# mv/ln window would fail. Idempotent: an already-symlinked lane is skipped.
set -u
R=/home/jubooz/landscape_signatures
SRC=$R/v2_data/corrected_crops
DST=/media/jubooz/DISK_2/v2_offload/corrected_crops
LOG=$R/v2_data/logs/crop_offload.log
LANES=${LANES:-"commons google mapillary_pano_ch mapillary_sequence flickr_core commons_core mapillary_pano"}
exec >>"$LOG" 2>&1
echo "[$(date -Is)] crop offload start (lanes: $LANES)"
mkdir -p "$DST"

busy() {   # is any extractor unit still running that reads the crop dirs?
  systemctl --user is-active --quiet v2part-aim && return 0
  systemctl --user is-active --quiet v2core-aim && return 0
  systemctl --user is-active --quiet v2core-vjepa2 && return 0
  systemctl --user is-active --quiet v2-finalize && return 0
  return 1
}

for lane in $LANES; do
  s="$SRC/$lane"
  [ -L "$s" ] && { echo "  $lane: already a symlink — skip"; continue; }
  [ -d "$s" ] || { echo "  $lane: absent — skip"; continue; }
  echo "[$(date -Is)]   copying $lane ..."
  mkdir -p "$DST/$lane"
  rsync -a --delete "$s/" "$DST/$lane/" || { echo "  $lane: RSYNC FAILED"; continue; }
  read -r NS BS <<<"$(find "$s" -type f -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')"
  read -r ND BD <<<"$(find "$DST/$lane" -type f -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')"
  if [ "$NS" != "$ND" ] || [ "$BS" != "$BD" ] || [ "$NS" = "0" ]; then
    echo "  $lane: VERIFY FAILED (src $NS/$BS vs dst $ND/$BD) — source kept, no swap"
    continue
  fi
  echo "  $lane: verified $NS files / $BS bytes"
  while busy; do echo "  $lane: waiting for extractors before swap ($(date -Is))"; sleep 600; done
  rm -rf "$s" && ln -s "$DST/$lane" "$s" \
    && echo "[$(date -Is)]   $lane SWAPPED -> symlink (root free now $(df -BG --output=avail / | tail -1 | tr -d ' '))" \
    || echo "  $lane: SWAP FAILED — check by hand"
done
echo "[$(date -Is)] crop offload DONE — root free $(df -BG --output=avail / | tail -1 | tr -d ' ')"
