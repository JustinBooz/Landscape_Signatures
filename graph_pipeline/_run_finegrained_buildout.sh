#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Fine-grained build-out driver (7B / native4096) — CHEAP -> HEAVY, ONE strict
# sequential GPU job at a time, artifact-gated (gate on outputs, not markers;
# results_1_audit F9). GPU = torch in baukultur_vpr (the 5090), like s09c/s07h/s19.
#
# PREPARE-ONLY — launch manually when ready. Steps 1–4 fit alongside the running
# DINOv3 inference server (~15 GB; steps need ≤ ~4 GB each). The Stage-A caption
# pass (step 5) is a SEPARATE manual job: it needs the inference server stopped
# (to free VRAM) AND the external drives rotated for image extraction.
#
# Launch (detached, oomd-safe):
#   setsid nohup systemd-run --user -p ManagedOOMPreference=avoid \
#     --unit finegrained -- bash graph_pipeline/_run_finegrained_buildout.sh \
#     > graph_pipeline/finegrained.log 2>&1 &
#   # or simply:  bash graph_pipeline/_run_finegrained_buildout.sh
#   # FORCE=1 rebuilds even if outputs exist.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=graph_pipeline/outputs
FORCE="${FORCE:-0}"

log(){ echo "[buildout $(date +%H:%M:%S)] $*"; }
run(){ log "RUN: $*"; env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "$@";
       rc=$?; [ $rc -ne 0 ] && { log "FAILED rc=$rc — STOP (sequential gate)"; exit $rc; }; return 0; }
have(){ [ -s "$1" ] && [ "$FORCE" != 1 ]; }

log "fine-grained build-out start (FORCE=$FORCE)"
$PY - <<'PY'
import torch
print(f"[buildout] torch {torch.__version__} cuda={torch.cuda.is_available()} "
      f"dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
PY

# 1) CHEAP — local nearest visual neighbours (CPU; all 116 community medoids)
if have "$OUT/local_neighbors.json"; then log "skip [1] local_neighbors (exists)";
else run $PY graph_pipeline/s_local_neighbors.py --k 100; fi

# 2+3) archetypal analysis: K=48 fit + full 7.2M convex-mixture assignment (GPU)
if have "$OUT/archetypes/archetype_mixture_full.npy"; then log "skip [2] archetypes (full mixture exists)";
else run $PY graph_pipeline/s_archetypes.py --device cuda --k 48 --n-fit 40000 --iters 400 --assign-full; fi

# 4) extended/finer 7B axes (ICA): fit + full 7.2M GPU scoring
if have "$OUT/axes_extra/axes_extra_scores_full.npy"; then log "skip [3] axes_extra (full scores exist)";
else run $PY graph_pipeline/s_axes_extra.py --device cuda --n-components 32 --n-fit 50000 --score-full; fi

log "COMPUTE BUILD-OUT COMPLETE (local-nn + archetypes + extended-axes)."
log "Next (SEPARATE — drives + GPU): all-116 community captioning ::"
log "   1) stop the DINOv3 inference server (free VRAM)"
log "   2) rotate external drives, repeat:  $PY graph_pipeline/extract_archetype_images.py"
log "   3) caption (vlm_gemma4 env):  python graph_pipeline/caption_archetypes.py --models qwen3.5,gemma4-e4b"
log "   4) refresh webapp data:  $PY webapp/prepare_data.py   (folds new captions + archetypes/axes into the UI)"
