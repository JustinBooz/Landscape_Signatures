#!/bin/bash
# VLM-prep lane (2026-06-08, user direction: after parity+ws12, launch straight
# into the axis naming/description + generative-VLM characterization). This lane
# does the CPU-only preparation so the GPU captioner is one OK away; it does NOT
# launch the captioner (caption_archetypes.py is GPU-heavy + needs an env, the
# tar drives mounted, and an explicit OK — feedback_no_heavy_processes).
#
# Gates:
#   1. AXIS_ATLAS_DONE.marker   — axis projectors emitted (patch-grounding input)
#   2. persistence atlas regenerated on the post-parity consensus
#      (outputs/persistence_atlas/atlas.parquet newer than the parity marker)
#   3. grace-wait GAP_VERDICT_REFRESH_DONE (≤3h) for the gap mode-roots, then
#      proceed WITHOUT modes (the sampler degrades gracefully — axes+communities
#      still sampled; modes folded in only if mode_roots_pooled_top50 exists)
# Then refresh the archetype sample (N=100/cap150) against the fresh atlas+roots
# and run the read-only extraction-coverage check. Marker: VLM_PREP_DONE.marker.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=vlm_prep_lane.log
NI="ionice -c2 -n7 nice -n15"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $lf"
  $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }

mark "=== VLM-prep lane (PID $$) — waiting on AXIS_ATLAS_DONE ==="
w=0
until [ -f AXIS_ATLAS_DONE.marker ]; do sleep 600; w=$((w+600))
  [ $((w%7200)) -eq 0 ] && mark "…waiting on AXIS_ATLAS_DONE (${w}s)"; done

mark "axis projectors ready"
# No separate persistence-atlas wait: the modes hard-gate below requires
# GAP_VERDICT_REFRESH_DONE, which requires BACKBONE_PARITY_DONE, by which point
# the persistence-atlas lane has already regenerated atlas.parquet on the
# post-parity consensus. Waiting on modes subsumes both dependencies.

# HARD gate on the mode-roots: the VLM runs ALL-TOGETHER (axes+communities+modes
# in ONE captioning pass, never piecemeal — user 2026-06-08), so do NOT build the
# sample until the modes exist. No grace-then-proceed-without. (gap-refresh is
# CPU-only and sequenced AFTER parity, so this can be a long wait; that's fine —
# the captioner is a single OK-gated run that wants the complete set.)
mark "WAITING (hard) for GAP_VERDICT_REFRESH_DONE — modes REQUIRED for the all-together VLM sample"
w=0
until [ -f GAP_VERDICT_REFRESH_DONE.marker ]; do
  sleep 600; w=$((w+600))
  [ $((w%10800)) -eq 0 ] && { mark "…still waiting on mode-roots (${w}s)"; \
    post ":hourglass: VLM-prep still waiting on gap mode-roots (all-together requirement, ${w}s) — not building until modes land."; }
done
MODES=" + modes"
mark "mode-roots present — building the COMPLETE all-together sample (axes+communities+modes)"

run "archetype_samples" "vlmprep_build.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python build_archetype_samples.py --n 100 --cap 150
[ $? -ne 0 ] && { post ":x: VLM-prep: build_archetype_samples FAILED (vlmprep_build.log)"; exit 1; }

run "extraction_coverage" "vlmprep_coverage.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python extract_archetype_images.py --coverage-only
crc=$?
NROWS=$(python3 -c "import pandas as pd;print(len(pd.read_parquet('outputs/archetype_samples.parquet')))" 2>/dev/null)
NARCH=$(python3 -c "import pandas as pd;print(pd.read_parquet('outputs/archetype_samples.parquet')['archetype_id'].nunique())" 2>/dev/null)
COV=$(grep -m1 -iE "reachable|coverage" vlmprep_coverage.log 2>/dev/null | head -c 200)
touch VLM_PREP_DONE.marker
post ":framed_picture: VLM characterization STAGED — archetype_samples.parquet refreshed (${NROWS} rows / ${NARCH} archetypes: axis poles + communities${MODES}). Coverage: ${COV:-see vlmprep_coverage.log}. To CAPTION (all GPU/OK-gated, NOT auto-run): (1) mount all 5 tar drives → full coverage; (2) bash _setup_vlm_env.sh [needs OK — creates conda env + ~30GB weights]; (3) RE-CHECK MODELS{} in caption_archetypes.py (the VLM field turns over monthly); (4) run caption_archetypes.py in a GPU window [needs OK]."
mark "=== VLM-prep lane complete (coverage rc=$crc) ==="
