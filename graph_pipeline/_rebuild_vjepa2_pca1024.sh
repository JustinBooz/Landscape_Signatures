#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — DO NOT RUN. Replaced by the single strict-sequential
# driver _finish_all_sequential.sh (systemd unit `finish-all`) after the parallel
# self-healing lanes mis-sequenced + crashed on GPU contention. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# Rebuild the vjepa2 pca1024 DR tier (s04 kNN / s05 graph / s06 Leiden) that was
# skipped after its faiss s04 aborted (rc=134, CUDA assert) under GPU VRAM
# contention on 2026-06-08. The pca_1024.mmap (s03c, 29.5 GB) is INTACT — only
# kNN/graph/Leiden are missing. faiss s04 needs ~15 GB VRAM, so this WAITS for a
# sustained free-VRAM window before the GPU steps rather than re-contending.
# Low priority: a diagnostic PCA tier, NOT on the canonical/continuum path —
# phase-C s07e simply gains one more vjepa2 tier when this lands.
# Marker: VJEPA2_PCA1024_REBUILD_DONE.marker
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
source "$REPO/.env" 2>/dev/null
export PYTHONUNBUFFERED=1 LANDSCAPE_VARIANT=vjepa2 REDUCTION_TAG=pca1024 LEAN_COMPARISON=1
CONDA=/home/jubooz/anaconda3/condabin/conda
NI="ionice -c2 -n7 nice -n12"
LOCK="$PIPE/.gpu.lock"     # shared GPU mutex — serialize vs deferred s19 / any GPU lane
FLOCK="flock -w 36000 $LOCK"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a vjepa2_pca1024_rebuild.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
# wait until >= $1 MB free, sustained over 2 polls (avoid a transient gap); 10h cap
gpu_free_wait(){ local need="$1" w=0 ok=0 f
  while [ $w -lt 36000 ]; do
    f=$(free_mb); f=${f:-0}
    if [ "$f" -ge "$need" ]; then ok=$((ok+1)); [ $ok -ge 2 ] && { mark "GPU has ${f}MB free (>= ${need}) — proceeding"; return 0; }
    else ok=0; fi
    [ $((w%600)) -eq 0 ] && mark "…waiting for ${need}MB GPU free (now ${f}MB free, ${w}s)"
    sleep 30; w=$((w+30))
  done
  mark "10h cap — proceeding regardless"; return 0
}
run(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $lf"; $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }
# Retry a GPU step on failure — faiss/Leiden CUDA aborts here are transient VRAM
# contention, not bugs: wait for headroom, try; on failure raise the headroom bar
# and retry (up to 6×). Self-heals against a race where parity re-grabs the GPU.
attempt_gpu(){ local nm="$1" lf="$2" minfree="$3"; shift 3; local try=0
  while [ $try -lt 6 ]; do
    try=$((try + 1)); gpu_free_wait "$minfree"
    run "$nm (try $try)" "$lf" "$@" && return 0
    mark "$nm try $try FAILED (likely GPU contention) — raising headroom bar + retry"
    minfree=$((minfree + 3000)); sleep 90
  done
  return 1
}
# Hard sequencing gate (user 2026-06-08: "no concurrent GPU, no OOM"): do NOT
# start until parity's vith (phase B) GPU tasks are done — i.e. parity has entered
# phase C (CPU-only s07e/s07f/s20, GPU-free), or parity is fully done / exited.
# Only then is the GPU free of parity's faiss/Leiden, so the rebuild can't OOM it.
wait_parity_vith_done(){ local w=0
  while true; do
    grep -q "phase C" backbone_parity.log 2>/dev/null && { mark "parity reached phase C — vith GPU tasks done"; return 0; }
    [ -f BACKBONE_PARITY_DONE.marker ] && { mark "parity fully done"; return 0; }
    systemctl --user is-active backbone-parity.service >/dev/null 2>&1 || { mark "parity lane inactive — assuming vith done"; return 0; }
    [ $((w % 600)) -eq 0 ] && mark "…waiting for parity vith (phase B) to finish before rebuilding (no concurrent GPU)"
    sleep 60; w=$((w + 60))
  done
}

mark "=== vjepa2 pca1024 rebuild (PID $$) — mmap intact, rebuilding kNN/graph/Leiden ==="
mark "GATED on parity vith (phase B) completing — will NOT touch the GPU until parity is off it"
wait_parity_vith_done
attempt_gpu "s04_pca1024" vjepa2_rebuild_s04.log 16000 \
  $FLOCK $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 4 \
  || { post ":x: vjepa2 pca1024 s04 (kNN) FAILED after retries — vjepa2_rebuild_s04.log"; exit 1; }
run "s05_pca1024" vjepa2_rebuild_s05.log \
  $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 5 \
  || { post ":x: vjepa2 pca1024 s05 (graph) FAILED — vjepa2_rebuild_s05.log"; exit 1; }
attempt_gpu "s06_pca1024" vjepa2_rebuild_s06.log 10000 \
  $FLOCK $CONDA run --no-capture-output -n rapids_umap python run_pipeline.py --only 6 \
  || { post ":x: vjepa2 pca1024 s06 (Leiden) FAILED after retries — vjepa2_rebuild_s06.log"; exit 1; }
touch VJEPA2_PCA1024_REBUILD_DONE.marker
post ":white_check_mark: vjepa2 pca1024 tier REBUILT (kNN+graph+Leiden) — the tier dropped by the 2026-06-08 OOM is restored. Re-run the 3-variant s07e to fold it back into the consensus."
mark "=== rebuild complete ==="
