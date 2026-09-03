#!/bin/bash
# Gap-statistic verdict refresh — V2 mode-persistence readout
# (gap_manifold_null_spec.md V2, 2026-06-07): once the instrument is CERTIFIED
# (GAP_BATTERY_CERTIFIED.marker) and the backbones are symmetric
# (BACKBONE_PARITY_DONE.marker — vjepa2 needs its reference Leiden + kNN, and
# the verdict should land on the final label set), re-run s07g per backbone:
#   1. fitted-vMF report if missing (context descriptor; sphere reports exist)
#   2. the paired manifold null (B=12) with --gap-readout modes and
#      --gap-ensemble-verdict — V2 rule: the mode-persistence gap ALONE is the
#      gap-family evidence bit (sphere/vmf stay descriptors; the v1 all-three
#      rule is retired — see spec V2 postmortem).
# Writes clusterability_report_manifoldnull.json per variant (modes readout owns
# the canonical name). Positive-only at the k=100 density scale. CPU-only,
# niced. Marker: GAP_VERDICT_REFRESH_DONE.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=gap_verdict_refresh.log
NI="ionice -c2 -n7 nice -n15"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $lf"
  $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }

mark "=== gap verdict-refresh lane (PID $$) — waiting on certification ==="
# DECOUPLED from parity 2026-06-08 (shortest-time re-sequence): the mode-roots +
# verdict only need each backbone's NATIVE reference Leiden (present now) — parity
# adds diagnostic PCA tiers that do NOT change the native canonical labels, and
# s07g is independent of parity's s07e consensus. Running on native NOW (on the
# CPU freed by moving s19 to the GPU, in parallel with parity on the GPU) is the
# shortest path to the modes -> the all-together VLM. Backbones whose native
# reference Leiden is missing are skipped below.
w=0
until [ -f GAP_BATTERY_CERTIFIED.marker ]; do
  sleep 300; w=$((w+300))
  [ $((w%3600)) -eq 0 ] && mark "…waiting on GAP_BATTERY_CERTIFIED (${w}s)"
done
mark "certified — running ensemble per backbone on the NATIVE reference Leiden"

for cfg in "7b:native4096:outputs" "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VAR TAG OUT <<< "$cfg"
  export LANDSCAPE_VARIANT=$VAR REDUCTION_TAG=$TAG
  if [ ! -f "$OUT/leiden_${TAG}_k100_snn_jaccard_res100_seed0.npy" ]; then
    mark "SKIP $VAR — no reference Leiden"; continue
  fi
  if [ ! -s "$OUT/clusterability_report_vmfnull.json" ]; then
    run "s07g_vmf_$VAR" "gapref_s07g_vmf_$VAR.log" \
      $CONDA run --no-capture-output -n baukultur_vpr python s07g_clusterability.py \
      --gap-nulls 3 --gap-null vmf
  else mark "$VAR vmf report exists — skip"; fi
  if [ -s "$OUT/clusterability_report_manifoldnull.json" ]; then
    mark "$VAR manifold report exists — skip (rm to force)"
  else
    run "s07g_manifold_$VAR" "gapref_s07g_manifold_$VAR.log" \
      $CONDA run --no-capture-output -n baukultur_vpr python s07g_clusterability.py \
      --gap-nulls 12 --gap-null manifold --gap-readout modes --gap-ensemble-verdict
  fi
  RJ="$OUT/clusterability_report_manifoldnull.json"
  [ -s "$RJ" ] && post ":dart: $VAR mode-persistence gap (V2): $(python3 -c "
import json; r=json.load(open('$RJ')); g=r.get('gap_statistic') or {}; e=r.get('gap_ensemble') or {}
print(f\"gap={g.get('gap'):.4f} s_k={g.get('s_k'):.4f} n_modes={g.get('n_modes_above_flat_max_mean')} | fires={e.get('manifold_fires')} evidence={e.get('evidence')} | verdict: {r.get('verdict','')[:60]}\")" 2>/dev/null)"
done
touch GAP_VERDICT_REFRESH_DONE.marker
post ":tada: Gap verdict refresh COMPLETE — V2 mode-persistence clusterability reports written for all available backbones (clusterability_report_manifoldnull.json; n_modes_above_flat_max = the measured mode count)."
mark "=== refresh complete ==="
