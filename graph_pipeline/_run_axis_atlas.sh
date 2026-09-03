#!/bin/bash
# Axis-atlas projector lane (2026-06-08, user direction: after PCA-parity + ws12
# complete, launch straight into the naming/description of the shared low-D
# landscape axes + the VLM characterization — and DROP raw-UMAP baselines).
#
# The 16 cross-model axes themselves are ALREADY delivered (outputs/axis_atlas/
# axes.{json,md}, axis_scores.parquet — Jun 7) and depend only on the unchanged
# native subspaces, so there is nothing to re-discover. The single missing
# artifact is axis_projectors.npz (per-backbone W@V), which the VLM patch-
# grounding needs and the original run predates. We emit JUST that here, via the
# cheap --projectors-only fast path (2M-subsample bases + CCA, no 7.1M
# re-scoring), gated behind parity+ws12 purely so it does not contend with their
# CPU/memory bandwidth. Marker: AXIS_ATLAS_DONE.marker.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=axis_atlas_lane.log
NI="ionice -c3 nice -n18"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

mark "=== axis-atlas projector lane (PID $$) — waiting on PARITY + WS12 ==="
w=0
until [ -f BACKBONE_PARITY_DONE.marker ] && [ -f WS12_TIER1_DONE.marker ]; do
  sleep 600; w=$((w+600))
  [ $((w%7200)) -eq 0 ] && mark "…waiting (parity=$([ -f BACKBONE_PARITY_DONE.marker ] && echo y || echo n) ws12=$([ -f WS12_TIER1_DONE.marker ] && echo y || echo n), ${w}s)"
done
mark "gates open — emitting axis projectors (projectors-only, niced)"
$NI $CONDA run --no-capture-output -n baukultur_vpr \
  python make_axis_atlas.py --projectors-only > axis_projectors_run.log 2>&1
rc=$?
mark "projectors rc=$rc"
if [ $rc -eq 0 ] && [ -s outputs/axis_atlas/axis_projectors.npz ]; then
  touch AXIS_ATLAS_DONE.marker
  post ":compass: Axis projectors emitted (axis_projectors.npz: per-backbone W@V for VLM patch-grounding). The 16 named axes were already delivered (outputs/axis_atlas/axes.md). VLM-prep lane unblocked."
else
  post ":x: Axis projector emit FAILED (rc=$rc) — axis_projectors_run.log. VLM-prep will stall (patch-grounding needs the projector)."
fi
mark "=== axis-atlas projector lane complete ==="
