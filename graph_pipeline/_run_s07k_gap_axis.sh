#!/bin/bash
# s07k gap-null sensitivity axis (2026-06-07, user-requested): after the
# certified verdict-refresh produces the k=100 modes reports, re-run s07k per
# backbone with --gap-ks 50,200 — computes the mode-persistence gap at the two
# other density scales (cached) and folds the nulls × k axis + scale-stability
# line into tooling_sensitivity_{tag}. CPU, niced. Marker: S07K_GAP_AXIS_DONE.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=s07k_gap_axis.log
NI="ionice -c2 -n7 nice -n15"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

mark "=== s07k gap-axis lane (PID $$) — waiting on GAP_VERDICT_REFRESH_DONE ==="
until [ -f GAP_VERDICT_REFRESH_DONE.marker ]; do sleep 600; done
mark "verdict refresh done — computing nulls x k axis per backbone"
for cfg in "7b:native4096" "vith16plus:native1280" "vjepa2:native1664"; do
  IFS=: read -r VAR TAG <<< "$cfg"
  export LANDSCAPE_VARIANT=$VAR REDUCTION_TAG=$TAG
  mark "START s07k_axis_$VAR"
  $NI $CONDA run --no-capture-output -n baukultur_vpr \
    python s07k_sensitivity.py --gap-ks 50,200 > "s07k_axis_$VAR.log" 2>&1
  rc=$?
  mark "END s07k_axis_$VAR rc=$rc"
  [ $rc -ne 0 ] && post ":warning: s07k gap-axis rc=$rc for $VAR (s07k_axis_$VAR.log)"
done
touch S07K_GAP_AXIS_DONE.marker
post ":straight_ruler: s07k gap-null axis COMPLETE — mode-persistence gap at k=50/100/200 + scale-stability verdicts in tooling_sensitivity_*.json for all backbones."
mark "=== gap-axis lane complete ==="
