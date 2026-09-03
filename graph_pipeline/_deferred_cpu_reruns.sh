#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — DO NOT RUN. Replaced by the single strict-sequential
# driver _finish_all_sequential.sh (systemd unit `finish-all`) after the parallel
# self-healing lanes mis-sequenced + crashed on GPU contention. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# Deferred re-run of the two jobs orphaned by the 2026-06-08 OOM. Runs ONLY after
# BACKBONE_PARITY_DONE (by which point parity AND ws12 are both finished — parity
# phase C gates on WS12_TIER1_DONE — so the GPU is idle except a possibly-running
# pca1024 rebuild, which we exclude via the shared GPU lock).
#   1. s19 7B nesting — GPU-ONLY (never CPU), serialized through the .gpu.lock
#      mutex (_gpu_run.sh) so it can't race the rebuild for VRAM. Skips if present.
#   2. s07k gap-axis sensitivity, all 3 backbones — CPU, serial, thread-capped
#      (the BLAS-oversubscription lesson), each guarded by a resume sub-marker.
# Self-healing: each sub-job retries up to 3x in-process; the whole lane is
# idempotent, so a crash + supervisor/systemd relaunch resumes from the last
# completed sub-job. Final marker: DEFERRED_CPU_RERUNS_DONE.marker
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
GPU=$PIPE/_gpu_run.sh
NI="ionice -c2 -n7 nice -n12"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a deferred_cpu_reruns.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
# retry <n> <name> <cmd...>  — run cmd up to n times, return last rc
retry(){ local n="$1" nm="$2"; shift 2; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "START $nm (try $t/$n)"; "$@"; rc=$?
    mark "END $nm try $t rc=$rc"; [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }

mark "=== deferred re-runs (PID $$) — waiting on BACKBONE_PARITY_DONE (box free) ==="
w=0
until [ -f BACKBONE_PARITY_DONE.marker ]; do sleep 300; w=$((w+300))
  [ $((w%3600)) -eq 0 ] && mark "…still waiting on BACKBONE_PARITY_DONE (${w}s)"; done
mark "box free — s19 7B (GPU, via .gpu.lock) then s07k x3 (CPU, serial, thread-capped)"

# 1. s19 7B nesting — GPU-ONLY (S19_DEVICE=cuda), through the GPU mutex (flock +
#    >=18 GB free). NEVER CPU. s19_gpu's own expandable_segments + shrink-on-OOM
#    handle native4096's near-32GB peak once it has the card to itself.
if [ -s outputs/ws1_nesting.parquet ]; then
  mark "s19 7B nesting already present — skip"
else
  retry 3 "s19_7b_nesting" env LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 S19_DEVICE=cuda $NI \
    bash "$GPU" 18000 s19_7b \
    $CONDA run --no-capture-output -n baukultur_vpr python s19_unit_geometry.py --force \
    > s19_7b_nesting_redo.log 2>&1
  if [ -s outputs/ws1_nesting.parquet ]; then mark "s19 7B nesting DONE"
  else mark "s19 7B nesting STILL MISSING after retries"; post ":warning: deferred s19 7B nesting failed after retries (s19_7b_nesting_redo.log) — GPU-only, check CUDA/VRAM"; fi
fi

# 2. s07k gap-axis sensitivity — all 3 backbones, SERIAL, thread-capped. Each
#    guarded by a resume sub-marker so relaunch never redoes a finished backbone.
for cfg in "7b:native4096" "vith16plus:native1280" "vjepa2:native1664"; do
  IFS=: read -r VAR TAG <<< "$cfg"
  sm=".deferred_s07k_$VAR.done"
  [ -f "$sm" ] && { mark "s07k $VAR already done — skip"; continue; }
  retry 3 "s07k_$VAR" env LANDSCAPE_VARIANT=$VAR REDUCTION_TAG=$TAG $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python s07k_sensitivity.py --gap-ks 50,200 \
    > "s07k_redo_$VAR.log" 2>&1
  if [ $? -eq 0 ]; then touch "$sm"; mark "s07k $VAR DONE"
  else post ":warning: deferred s07k $VAR failed after retries (s07k_redo_$VAR.log)"; fi
done

touch DEFERRED_CPU_RERUNS_DONE.marker
post ":white_check_mark: Deferred re-runs DONE (GPU-serialized, no oversubscription): s19 7B nesting (GPU) + s07k gap-axis sensitivity k=50/100/200 x3 backbones."
mark "=== deferred re-runs complete ==="
