#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — DO NOT RUN. Replaced by the single strict-sequential
# driver _finish_all_sequential.sh (systemd unit `finish-all`) after the parallel
# self-healing lanes mis-sequenced + crashed on GPU contention. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# Post-cascade s20 (STL × representation-scale concordance) RE-RUN (user 2026-06-08:
# "s20 needs to be redone after the parity completes"). WHY: s20's C1 partition
# sweep enumerates ALL leiden_*.npy, and the pca1024 tier labelings land late —
# vith's from parity phase B, vjepa2's from the SEPARATE pca1024 rebuild lane that
# finishes around/after parity phase C. parity's own phase-C s20 for vjepa2 runs
# BEFORE the rebuild's Leiden exists, so it's stale. This lane waits until the FULL
# leiden set is final (parity done + vjepa2 pca1024 rebuilt) and re-runs s20 for
# vith + vjepa2, clearing the stale C1 artifact + report first (exactly as parity
# does). 7b gains no new tier (no 7b pca1024 rebuild) -> skipped. CPU-only
# (baukultur_vpr), thread-capped, self-healing, does NOT block the VLM lane.
# Marker: S20_REDO_DONE.marker
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
SI=/usr/bin/systemctl
NI="ionice -c2 -n7 nice -n12"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a s20_redo.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
retry(){ local n="$1" nm="$2"; shift 2; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "START $nm (try $t/$n)"; "$@"; rc=$?
    mark "END $nm try $t rc=$rc"; [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }

[ -f S20_REDO_DONE.marker ] && { mark "already done — exit"; exit 0; }

# gate 1: parity fully done (its phase-C refreshes + vith pca1024 Leiden exist)
mark "=== s20 redo (PID $$) — waiting for BACKBONE_PARITY_DONE ==="
w=0; until [ -f BACKBONE_PARITY_DONE.marker ]; do sleep 300; w=$((w + 300))
  [ $((w % 3600)) -eq 0 ] && mark "…waiting BACKBONE_PARITY_DONE (${w}s)"; done
# gate 2: vjepa2 pca1024 Leiden must exist (the late tier label) — or the rebuild
# lane is gone / 2h cap, so we never block forever on a failed rebuild.
mark "parity done — waiting for the vjepa2 pca1024 rebuild so s20 sees the final leiden set"
w=0
until [ -f VJEPA2_PCA1024_REBUILD_DONE.marker ]; do
  $SI --user is-active vjepa2-pca1024-rebuild.service >/dev/null 2>&1 || { mark "rebuild lane inactive — proceeding (no more vjepa2 tiers coming)"; break; }
  [ $w -ge 7200 ] && { mark "2h cap — proceeding without the rebuild marker"; break; }
  sleep 120; w=$((w + 120))
done

# re-run s20 for the variants that gain pca1024 tier labelings (NOT 7b). Clear the
# stale C1 artifact + report first (C2-C5 checkpoints stay valid), as parity does.
mark "re-running s20 for vith16plus + vjepa2 (fresh C1 partition sweep over the final leiden set)"
for cfg in "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VA TA OUT <<< "$cfg"
  sm=".s20_redo_$VA.done"
  [ -f "$sm" ] && { mark "s20 $VA already redone — skip"; continue; }
  rm -f "$OUT/stl_partition_sweep.parquet" "$OUT/stl_concordance_report.json"
  retry 3 "s20_redo_$VA" env LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python s20_stl_concordance.py \
    > "s20_redo_$VA.log" 2>&1
  if [ -s "$OUT/stl_concordance_report.json" ]; then touch "$sm"; mark "s20 $VA redone OK"
  else post ":warning: s20 redo $VA produced no stl_concordance_report.json (s20_redo_$VA.log)"; fi
done
touch S20_REDO_DONE.marker
post ":jigsaw: s20 STL-concordance RE-RUN after parity — vith + vjepa2 refreshed over the final leiden set (incl. the pca1024 tiers)."
mark "=== s20 redo complete ==="
