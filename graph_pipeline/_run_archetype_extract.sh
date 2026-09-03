#!/bin/bash
# Archetype-image extraction + auto-fill-on-mount watcher (2026-06-08, user: "start
# grabbing them, I don't want to be the source of downstream delays"). Extracts the
# reachable archetype JPEGs from the mounted WebDataset tars NOW (CPU/IO only — no
# GPU, tar I/O is on the external drives while parity's I/O is on the NVMe, so no
# contention), then watches for additional drive mounts and re-extracts to fill in
# the rest. Idempotent (skip-existing), so re-runs only fetch what's missing.
# Exits when every needed shard has been reached, or after a 24h cap.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
COV=outputs/archetype_images/coverage.json
NI="ionice -c2 -n7 nice -n12"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a archetype_extract.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
covline(){ python3 -c "
import json
try:
    r=json.load(open('$COV')); m=len(r.get('tars_missing',[]))
    print(f\"{r.get('images_reachable','?')}/{r.get('n_images','?')} images reachable, {m} tars still unreachable\")
except Exception: print('coverage.json not written yet')"; }
# signature of the mounted-drive SET (not just the count) — so a SWAP (one drive
# out, another in, count unchanged) is detected, not only additions/removals.
nmount(){ ls -d /media/jubooz/*/ 2>/dev/null | sort | md5sum | cut -d' ' -f1; }
done_yet(){ python3 -c "
import json,sys
try:
    r=json.load(open('$COV')); sys.exit(0 if not r.get('tars_missing') else 1)
except Exception: sys.exit(1)"; }
extract(){ mark "extracting (mounted volumes: $(nmount))"
  $NI $CONDA run --no-capture-output -n baukultur_vpr \
    python extract_archetype_images.py >> archetype_extract.log 2>&1
  mark "pass done — $(covline)"; }

smtime(){ stat -c %Y outputs/archetype_samples.parquet 2>/dev/null || echo 0; }
# The mode-root images are NOT in archetype_samples.parquet until parity ->
# gap-refresh -> the vlm-prep lane folds them in (VLM_PREP_DONE). So "complete"
# requires BOTH that final set AND every needed shard reached. Until then keep
# watching: re-extract on (a) a drive mount — fills unreachable shards — OR
# (b) archetype_samples.parquet changing — the refresh that ADDS the modes.
# Skip-existing makes every re-extract cheap (already-cached jpgs are stat-skipped).
final_done(){ [ -f VLM_PREP_DONE.marker ] && done_yet; }

mark "=== archetype-extract lane (PID $$) — initial extraction (axes+communities) ==="
extract
if final_done; then
  post ":inbox_tray: Archetype images FULLY extracted — $(covline). outputs/archetype_images/ ready for the VLM run."
  mark "complete"; exit 0
fi
post ":inbox_tray: Archetype images first pass (axes+communities) — $(covline). NOTE: mode-root images don't exist yet (they need parity→gap-refresh); this watcher auto-extracts them when archetype_samples.parquet refreshes, and auto-fills unreachable shards on drive mount. Only action on your side: mount the missing drive when convenient."

prev_m=$(nmount); prev_s=$(smtime); cap=86400; w=0
while [ $w -lt $cap ]; do
  if final_done; then
    post ":white_check_mark: Archetype images COMPLETE (axes+communities+modes) — $(covline). outputs/archetype_images/ fully populated."
    mark "final complete"; exit 0
  fi
  sleep 600; w=$((w+600))
  now_m=$(nmount); now_s=$(smtime); why=""
  [ "$now_m" != "$prev_m" ] && why="drive mount"
  [ "$now_s" != "$prev_s" ] && why="${why:+$why + }samples refresh (modes)"
  if [ -n "$why" ]; then
    prev_m=$now_m; prev_s=$now_s
    mark "change: $why — re-extracting"
    extract
    post ":inbox_tray: Re-extracted ($why) — $(covline)."
  fi
done
post ":hourglass: Archetype-extract watcher hit 24h cap — $(covline). Re-run _run_archetype_extract.sh if more shards/modes remain."
mark "24h cap"
