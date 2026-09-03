#!/usr/bin/env bash
# v_arch lane (user-approved 2026-07-06: "identical head whose target is
# buildings/architecture"). ONE strict-sequential driver, MARKER-GATED behind
# the v_texture lane so the two hours-long GPU extractions can never race:
#   gate  : graph_pipeline/VTEXTURE_LANE_DONE.marker present + GPU free
#   step 1: extract_varch (Mask2Former building pixels -> DINOv3 crop-and-
#           re-embed; ~9k frames per construction-era band; resumable;
#           CUDA-failure -> exit 99 -> watchdog restart from checkpoint)
#   step 2: health gate on the descriptors
#   step 3: within-density-band acceptance (does v_arch predict building AGE
#           within urbanization bands?) + non-arch scene-leakage control
set -u

REPO=/home/jubooz/landscape_signatures
OUTDIR=$REPO/graph_pipeline/outputs/arch_varch
LOG=$OUTDIR/extraction_lane.log
CONDA=/home/jubooz/anaconda3/condabin/conda

mkdir -p "$OUTDIR"
exec >>"$LOG" 2>&1

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[varch-lane] $1\"}" "$WEBHOOK_URL" >/dev/null || true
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

# FAIL-FORWARD gate (2026-07-06 "proceed automatically"): start when the
# texture lane has ENDED — success marker OR its unit no longer active — so a
# texture-side failure cannot strand this lane forever. A shared systemic
# failure (unmounted drives etc.) is caught by this lane's own health gates.
texture_lane_ended() {
    [ -f "$REPO/graph_pipeline/VTEXTURE_LANE_DONE.marker" ] && return 0
    systemctl --user is-active --quiet bidir-vtexture.service && return 1
    return 0
}

notify "queued: waiting for texture lane to END (marker or unit exit) + GPU free (poll 300s)"
while true; do
    if texture_lane_ended && ! gpu_busy; then
        cc=0
        while true; do
            if gpu_busy; then cc=0; else cc=$((cc+1)); fi
            [ "$cc" -ge 2 ] && break
            sleep 120
        done
        break
    fi
    sleep 300
done
if [ -f "$REPO/graph_pipeline/VTEXTURE_LANE_DONE.marker" ]; then
    notify "gate open: texture lane COMPLETE + GPU free — starting v_arch extraction"
else
    notify "gate open: texture lane ENDED WITHOUT its marker (check its log) — proceeding fail-forward with v_arch"
fi
cd "$REPO"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
attempt=0
while true; do
    attempt=$((attempt+1))
    $CONDA run --no-capture-output -n baukultur_vpr \
        python -m bidirectional_model.extract_varch --per-band 9000 --batch 16 --seg-batch 4
    rc=$?
    if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
        notify "extraction interrupted (rc=$rc) — checkpoint saved; re-run to resume"
        exit "$rc"
    fi
    if { [ "$rc" -eq 99 ] || [ "$rc" -eq 134 ] || [ "$rc" -eq 139 ]; } && [ "$attempt" -lt 24 ]; then
        notify "CUDA/heap failure rc=$rc (attempt $attempt/24) — restarting clean from checkpoint in 60s"
        sleep 60
        continue
    fi
    break
done
[ $rc -ne 0 ] && { notify "FAILED at extract_varch (rc=$rc after $attempt attempts) — STOPPED"; exit 1; }

HEALTH=$(/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'EOF'
import numpy as np
base = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/arch_varch"
try:
    va = np.load(f"{base}/v_arch.npy", mmap_mode="r")
    na = np.load(f"{base}/nonarch.npy", mmap_mode="r")
    gi = np.load(f"{base}/v_arch_gi.npy")
    ok = (va.shape[0] == na.shape[0] == len(gi) and va.shape[0] >= 10_000
          and va.shape[1] == 4096
          and np.isfinite(np.asarray(va[:1000], dtype=np.float32)).all())
    print(("OK" if ok else "FAIL") + f" | {va.shape[0]:,} frames, dim {va.shape[1]}")
except Exception as e:
    print(f"FAIL | {e}")
EOF
)
echo "$HEALTH"
[[ "$HEALTH" != OK* ]] && { notify "health gate FAILED ($HEALTH) — STOPPED"; exit 1; }
notify "steps 1-2/3 extraction healthy ($HEALTH) — running acceptance (CPU)"

nice -n 10 $CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_arch_within_band \
    --descriptor graph_pipeline/outputs/arch_varch/v_arch.npy \
    --descriptor-gi graph_pipeline/outputs/arch_varch/v_arch_gi.npy \
    --tag varch
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at arch within-band acceptance (rc=$rc)"; exit 1; }
nice -n 10 $CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_arch_within_band \
    --descriptor graph_pipeline/outputs/arch_varch/nonarch.npy \
    --descriptor-gi graph_pipeline/outputs/arch_varch/v_arch_gi.npy \
    --tag nonarch_ctrl
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at nonarch control (rc=$rc)"; exit 1; }

touch "$REPO/graph_pipeline/VARCH_LANE_DONE.marker"
notify "COMPLETE: v_arch extracted + acceptance-tested -> outputs/flora_arch_gate/arch_within_band_report_{varch,nonarch_ctrl}.md. Marker: VARCH_LANE_DONE.marker"
