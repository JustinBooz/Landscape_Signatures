#!/usr/bin/env bash
# L3 texture lane (user-approved 2026-07-06 "improve everything", track 3).
# ONE strict-sequential driver (never parallel GPU lanes — 2026-06-08 lesson):
#   gate  : GPU free (2 consecutive checks) — runs AFTER phase-4 training
#   step 1: extract_vtexture full run (GPU, hours; resumable + signal-safe):
#           Mask2Former segmentation + DINOv3-7B crop-and-re-embed over the
#           ~71k planned frames -> v_flora.npy + nonveg.npy (+ gi, fraction)
#   step 2: health-check the descriptors (rows, finiteness, alignment)
#   step 3: pre-registered within-band acceptance test (CPU, nice):
#           does v_texture predict composition WITHIN elevation bands?
#           + the scene-leakage CONTROL (nonveg descriptor — if the control
#           predicts within-band too, the "texture" signal is scene leakage)
#   step 4: chain the L3 teacher pipeline (T2 embed + T3 prototypes) via the
#           existing _run_texture_teacher_pipeline.sh (its own gates pass:
#           teacher_manifest.parquet exists, GPU free after step 1).
set -u

REPO=/home/jubooz/landscape_signatures
OUTDIR=$REPO/graph_pipeline/outputs/flora_vflora
LOG=$OUTDIR/extraction_lane.log
CONDA=/home/jubooz/anaconda3/condabin/conda

mkdir -p "$OUTDIR"
exec >>"$LOG" 2>&1

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[vtexture-lane] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

gpu_busy() {
    local used apps
    used=$(/usr/bin/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
    [ -z "${used:-}" ] && return 0
    [ "${used}" -ge 2048 ] && return 0
    [ "${apps:-0}" -gt 0 ] && return 0
    return 1
}

notify "queued: waiting for GPU free (poll 120s, 2 consecutive)"
cc=0
while true; do
    if gpu_busy; then cc=0; else cc=$((cc+1)); fi
    [ "$cc" -ge 2 ] && break
    sleep 120
done
notify "gate open: GPU free — starting v_texture extraction (hours)"
cd "$REPO"

# 1. Extraction (resumable; signal-safe). Watchdog loop: a CUDA failure exits 99
#    with the checkpoint flushed (dead contexts are unrecoverable in-process —
#    the 2026-07-06 OOM cascade); a fresh process resumes where it left off.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
attempt=0
while true; do
    attempt=$((attempt+1))
    $CONDA run --no-capture-output -n baukultur_vpr \
        python -m bidirectional_model.extract_vtexture --per-band 25000 --batch 16 --seg-batch 4
    rc=$?
    if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
        notify "extraction interrupted (rc=$rc) — checkpoint saved; re-run this lane to resume"
        exit "$rc"
    fi
    if { [ "$rc" -eq 99 ] || [ "$rc" -eq 134 ] || [ "$rc" -eq 139 ]; } && [ "$attempt" -lt 24 ]; then
        notify "CUDA/heap failure rc=$rc (attempt $attempt/24) — restarting clean from checkpoint in 60s"
        sleep 60
        continue
    fi
    break
done
[ $rc -ne 0 ] && { notify "FAILED at extract_vtexture (rc=$rc after $attempt attempts) — STOPPED"; exit 1; }

# 2. Health gate on ARTIFACTS (never markers)
HEALTH=$(/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'EOF'
import numpy as np
base = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora_vflora"
try:
    vf = np.load(f"{base}/v_flora.npy", mmap_mode="r")
    nv = np.load(f"{base}/nonveg.npy", mmap_mode="r")
    gi = np.load(f"{base}/v_flora_gi.npy")
    ok = (vf.shape[0] == nv.shape[0] == len(gi) and vf.shape[0] >= 10_000
          and vf.shape[1] == 4096
          and np.isfinite(np.asarray(vf[:1000], dtype=np.float32)).all())
    print(("OK" if ok else "FAIL") + f" | {vf.shape[0]:,} frames, dim {vf.shape[1]}")
except Exception as e:
    print(f"FAIL | {e}")
EOF
)
echo "$HEALTH"
[[ "$HEALTH" != OK* ]] && { notify "health gate FAILED ($HEALTH) — STOPPED before acceptance"; exit 1; }
notify "step 1-2/4 extraction healthy ($HEALTH) — running acceptance tests (CPU)"

# 3. Pre-registered acceptance test + scene-leakage control (CPU-only, nice)
nice -n 10 $CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_texture_within_band \
    --descriptor graph_pipeline/outputs/flora_vflora/v_flora.npy \
    --descriptor-gi graph_pipeline/outputs/flora_vflora/v_flora_gi.npy \
    --tag vtexture
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at within-band acceptance (rc=$rc)"; exit 1; }
nice -n 10 $CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_texture_within_band \
    --descriptor graph_pipeline/outputs/flora_vflora/nonveg.npy \
    --descriptor-gi graph_pipeline/outputs/flora_vflora/v_flora_gi.npy \
    --tag nonveg_ctrl
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at nonveg control (rc=$rc)"; exit 1; }
notify "step 3/4 acceptance + control done -> outputs/flora_arch_gate/within_band_report_{vtexture,nonveg_ctrl}.md"

# 4. Chain the L3 teacher (T2 embed + T3 prototypes; its own gates apply)
bash "$REPO/bidirectional_model/_run_texture_teacher_pipeline.sh"
rc=$?
[ $rc -ne 0 ] && { notify "teacher pipeline exited rc=$rc (see flora/teacher/pipeline.log)"; exit 1; }

touch "$REPO/graph_pipeline/VTEXTURE_LANE_DONE.marker"
notify "COMPLETE: v_texture extracted + acceptance-tested + teacher T2/T3 done. Marker: VTEXTURE_LANE_DONE.marker"
