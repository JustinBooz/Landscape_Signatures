#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — DO NOT RUN. Replaced by the single strict-sequential
# driver _finish_all_sequential.sh (systemd unit `finish-all`) after the parallel
# self-healing lanes mis-sequenced + crashed on GPU contention. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# RE-RUN the STALE phase-C s07e consensus for 7b + vith16plus (2026-06-08).
# WHY: parity's phase-A vjepa2 pca1024 kNN ABORTED (CUDA err 702 launch-timeout,
# rc=134); the vjepa2 pca1024 tier was salvaged LATE by the separate rebuild lane
# (leiden seed0 written 20:38). But parity's phase-C s07e for 7b (ran 19:53-20:24)
# and vith16plus (20:24-20:52) had ALREADY enumerated labelings BEFORE 20:38, so
# both computed cross-method consensus over 14 labelings, SILENTLY MISSING
# vjepa2:pca1024 (verified: 0 mentions in both logs). s07e for vjepa2 (ran 20:52,
# after 20:38) correctly has all 15 — it is NOT redone. s07f only references s07e in
# comments (does not load the consensus parquet) so it is NOT affected.
# CPU-only (s07e has 0 torch imports), thread-capped + niced, serial, idempotent,
# self-healing via systemd Restart=on-failure. Marker: S07E_RESTALE_DONE.marker
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
ALIGN="$PIPE/outputs/cross_variant_alignment.parquet"
NI="ionice -c2 -n7 nice -n12"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a s07e_restale.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
retry(){ local n="$1" nm="$2"; shift 2; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "START $nm (try $t/$n)"; "$@"; rc=$?
    mark "END $nm try $t rc=$rc"; [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }

[ -f S07E_RESTALE_DONE.marker ] && { mark "already done — exit"; exit 0; }
[ -s "$ALIGN" ] || { mark "alignment parquet missing ($ALIGN) — cannot run cross-variant s07e"; post ":x: s07e re-run: cross_variant_alignment.parquet missing"; exit 1; }
[ -s outputs_vjepa2/leiden_pca1024_k100_snn_jaccard_res100_seed0.npy ] || { mark "vjepa2 pca1024 seed0 still absent — refusing (would re-stale)"; exit 1; }

mark "=== s07e re-run (PID $$) — 7b + vith16plus, full 15 labelings incl. vjepa2:pca1024 ==="
for cfg in "7b:native4096" "vith16plus:native1280"; do
  IFS=: read -r VA TA <<< "$cfg"
  sm=".s07e_restale_$VA.done"
  [ -f "$sm" ] && { mark "s07e $VA already redone — skip"; continue; }
  retry 3 "s07e_$VA" env CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python -m s07e_cross_method_consensus \
    > "s07e_restale_$VA.log" 2>&1
  if grep -q "vjepa2:pca1024" "s07e_restale_$VA.log" 2>/dev/null; then
    touch "$sm"; mark "s07e $VA redone OK — now includes vjepa2:pca1024 (15 labelings)"
  else
    mark "s07e $VA redo did NOT pick up vjepa2:pca1024 — NOT marking done"
    post ":warning: s07e $VA re-run still missing vjepa2:pca1024 (s07e_restale_$VA.log)"
  fi
done
# only mark complete if BOTH sub-markers landed
if [ -f .s07e_restale_7b.done ] && [ -f .s07e_restale_vith16plus.done ]; then
  touch S07E_RESTALE_DONE.marker
  post ":repeat: s07e re-run COMPLETE — 7b + vith cross-method consensus rebuilt over the full 15 labelings (incl. the salvaged vjepa2:pca1024)."
  mark "=== s07e re-run complete ==="
else
  mark "s07e re-run incomplete — leaving marker absent for retry"; exit 1
fi
