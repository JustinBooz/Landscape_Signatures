#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — not used by the live orchestration. The strict-sequential
# driver _finish_all_sequential.sh (unit `finish-all`) runs one GPU job at a time by
# construction (single process), so this flock-mutex helper is unused. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# GPU MUTEX (2026-06-08). The single primitive that guarantees "one GPU job at a
# time" across every lane. Two layers:
#   (1) flock on .gpu.lock  -> mutual exclusion between all flock-aware GPU steps
#       (this wrapper + the `flock` prefix in _rebuild_vjepa2_pca1024.sh).
#   (2) sustained free-VRAM wait BEFORE launch -> also yields to NON-flock GPU
#       users (backbone-parity's own cugraph Leiden / faiss predate this wrapper),
#       so we never pounce while parity still holds the card.
# Usage:  _gpu_run.sh <minfree_mb> <tag> <command...>
# Holds the lock for the command's whole lifetime (fd 9), releases on exit (incl.
# crash -> self-healing: a died holder frees the lock for the next lane).
set -uo pipefail
PIPE=/home/jubooz/landscape_signatures/graph_pipeline
LOCK="$PIPE/.gpu.lock"
GLOG="$PIPE/gpu_lane.log"
MINFREE="${1:?usage: _gpu_run.sh <minfree_mb> <tag> <cmd...>}"
TAG="${2:?tag}"; shift 2
glog(){ echo "[$(date '+%F %T')] [gpu:$TAG pid$$] $*" >> "$GLOG"; }
free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
# wait until >= need MB free, sustained over 2 polls (skip a transient dip); 10h cap
wait_vram(){ local need="$1" w=0 ok=0 f
  while [ $w -lt 36000 ]; do
    f=$(free_mb); f=${f:-0}
    if [ "$f" -ge "$need" ]; then ok=$((ok+1)); [ $ok -ge 2 ] && { glog "VRAM ${f}MB >= ${need} — proceeding"; return 0; }
    else ok=0; fi
    [ $((w%600)) -eq 0 ] && glog "waiting for ${need}MB VRAM free (now ${f}MB)"
    sleep 30; w=$((w+30))
  done; glog "VRAM wait hit 10h cap — proceeding regardless"; return 0; }

glog "queued for GPU lock: $*"
exec 9>"$LOCK"
flock -w 36000 9 || glog "lock wait hit 10h cap — proceeding WITHOUT lock (!)"
glog "HOLD lock; gating on >= ${MINFREE}MB free"
wait_vram "$MINFREE"
glog "START $*"
"$@"; rc=$?
glog "END rc=$rc — releasing lock"
exec 9>&-
exit $rc
