#!/bin/bash
# vjepa2 MST repair (2026-06-07): ms=99 + ms=0 GPU MSTs crashed RAFT (massive ties
# + precision — fixed in s09_gpu_mst.py: jitter step 1e-13 + scipy CPU fallback).
# s07i self-heals ms=0 in-chain (it regenerates via the now-fixed script); this
# lane, gated on the chain finishing, rebuilds whatever is still missing and
# re-runs the consumers that executed against the incomplete MST set:
#   s09 (its ms=100 HDBSCAN tiers ran degraded) -> s07h (consumes s09 pointwise)
#   -> s07k (re-glob the full ms set) -> s14 (consumes s09/s07h gates).
# Stale outputs are DELETED before re-run (no-stale-results policy). Timing: this
# finishes well before ws12 Tier-1 does, so the parity lane's phase-C s07e/s07f
# refresh (gated on WS12_TIER1_DONE) consumes the REPAIRED hdbscan labels.
# Launch: systemd-run --user --collect -p ManagedOOMPreference=avoid \
#   --unit=vjepa2-mst-repair --working-directory=$PIPE bash _repair_vjepa2_mst.sh
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1 LANDSCAPE_VARIANT=vjepa2 REDUCTION_TAG=native1664 HDBSCAN_KNN_K=100
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
ALIGN="$PIPE/outputs/cross_variant_alignment.parquet"
MAIN=vjepa2_mst_repair.log
NI="ionice -c2 -n6 nice -n10"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $lf"
  $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }
gpu_busy(){ nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; }
gpu_wait(){ local w=0; while gpu_busy && [ $w -lt 21600 ]; do sleep 60; w=$((w+60)); done; }
OUT=outputs_vjepa2
MS99=$OUT/hdbscan_mst_native1664_k100_ms99.npy
MS0=$OUT/hdbscan_mst_native1664_k100_ms0.npy

mark "=== vjepa2 MST repair lane (PID $$) — waiting for VJEPA2_CHAIN_DONE ==="
until [ -f VJEPA2_CHAIN_DONE.marker ]; do sleep 300; done
mark "chain done — repairing"
if [ ! -f "$MS99" ]; then
  gpu_wait
  run "mst_ms99" "repair_ms99.log" $CONDA run --no-capture-output -n rapids_umap \
    python s09_gpu_mst.py --tag native1664 --k 100 --min-samples 99 --out "$MS99" \
    || { post ":x: vjepa2 ms=99 MST STILL failing after the tie-jitter fix + CPU fallback — needs eyes (repair_ms99.log)"; exit 1; }
else mark "ms99 already present"; fi
if [ ! -f "$MS0" ]; then
  gpu_wait
  run "mst_ms0" "repair_ms0.log" $CONDA run --no-capture-output -n rapids_umap \
    python s09_gpu_mst.py --tag native1664 --k 100 --min-samples 0 --out "$MS0" \
    || { post ":x: vjepa2 ms=0 MST STILL failing — needs eyes (repair_ms0.log)"; exit 1; }
else mark "ms0 already present (s07i self-heal or chain retry)"; fi
# s07i: re-run only if its verdict predates the ms0 MST it depends on
PH=$OUT/persistent_homology_native1664.json
if [ -f "$PH" ] && [ "$PH" -ot "$MS0" ]; then mark "s07i json predates ms0 — recomputing"; rm -f "$PH"; fi
[ -f "$PH" ] || run "s07i" "repair_s07i.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python s07i_persistent_homology.py
# consumers that ran against the incomplete MST set: DELETE stale, re-run.
# Staleness check (2026-06-07): the relaunched chain rebuilds ms99/ms0 itself
# (fixed s09_gpu_mst) BEFORE s09 — if the s09 pointwise parquet postdates both
# MSTs, the consumers already ran on the full set and this block is a no-op
# (avoids deleting fresh outputs + racing the concurrently-unparked ws12 lane).
PW=$OUT/hdbscan_pointwise_labels.parquet
if [ -s "$PW" ] && [ "$PW" -nt "$MS99" ] && [ "$PW" -nt "$MS0" ]; then
  mark "s09 outputs postdate the full MST set — consumers already fresh, skipping delete+rerun"
else
rm -f $OUT/hdbscan_pointwise_labels.parquet $OUT/hdbscan_noise_summary.csv \
      $OUT/hdbscan_vs_leiden_contingency.csv $OUT/cross_paradigm_support.parquet \
      $OUT/tooling_sensitivity_native1664.json $OUT/tooling_sensitivity_native1664.md \
      $OUT/landscape_embedding_analysis_master.parquet $OUT/cluster_signatures_summary.parquet
run "s09"  "repair_s09.log"  $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 9  || post ":warning: repair s09 rc!=0 (repair_s09.log)"
gpu_wait
run "s07h" "repair_s07h.log" $CONDA run --no-capture-output -n baukultur_vpr python -m s07h_cross_paradigm     || post ":warning: repair s07h rc!=0"
run "s07k" "repair_s07k.log" $CONDA run --no-capture-output -n baukultur_vpr python s07k_sensitivity.py        || post ":warning: repair s07k rc!=0"
CROSS_VARIANT_ALIGNMENT="$ALIGN" \
run "s14"  "repair_s14.log"  $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 14 || post ":warning: repair s14 rc!=0"
fi
touch VJEPA2_MST_REPAIR_DONE.marker
post ":wrench: vjepa2 MST repair lane done — MSTs verified/rebuilt; consumers re-run only if they predated the full MST set."
mark "=== repair complete ==="
