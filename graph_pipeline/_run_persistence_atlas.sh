#!/bin/bash
# Persistence-atlas lane (2026-06-07, user-requested deliverable): regenerate
# the cross-backbone persistence atlas AFTER the parity lane refreshes the
# 3-variant s07e consensus on the full DR-tier set (BACKBONE_PARITY_DONE) and,
# opportunistically, after the certified mode-persistence gap has produced its
# per-backbone reports (GAP_VERDICT_REFRESH_DONE — folded into the atlas header
# if present; we do NOT block on it longer than 2h past parity).
# Output: outputs/persistence_atlas/ (atlas.md, atlas.parquet, maps/).
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=persistence_atlas.log
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

mark "=== persistence-atlas lane (PID $$) — waiting on BACKBONE_PARITY_DONE ==="
w=0
until [ -f BACKBONE_PARITY_DONE.marker ]; do sleep 600; w=$((w+600))
  [ $((w%7200)) -eq 0 ] && mark "…waiting on parity (${w}s)"; done
mark "parity done — grace-waiting up to 2h for GAP_VERDICT_REFRESH_DONE"
w=0
until [ -f GAP_VERDICT_REFRESH_DONE.marker ] || [ $w -ge 7200 ]; do
  sleep 300; w=$((w+300)); done
mark "running atlas (gap-refresh present: $([ -f GAP_VERDICT_REFRESH_DONE.marker ] && echo y || echo n))"
ionice -c2 -n7 nice -n12 $CONDA run --no-capture-output -n baukultur_vpr \
  python make_persistence_atlas.py > persistence_atlas_run.log 2>&1
rc=$?
mark "atlas rc=$rc"
if [ $rc -eq 0 ]; then
  HEAD=$(grep -m1 "STRONG /" outputs/persistence_atlas/atlas.md 2>/dev/null)
  post ":world_map: Persistence atlas REGENERATED on the post-parity consensus — $HEAD — outputs/persistence_atlas/atlas.md (+maps, parquet)."
else
  post ":x: Persistence atlas FAILED (rc=$rc) — persistence_atlas_run.log"
fi
mark "=== atlas lane complete ==="
