#!/usr/bin/env bash
# One-off recovery lane (2026-07-08): the v_arch EXTRACTION finalized cleanly
# overnight (25,145 frames) but the lane died at a buggy health gate (system
# python3 lacks numpy) BEFORE the acceptance tests. This runs just the
# acceptance + control on the existing descriptors. CPU-only (thread-capped,
# niced) — safe alongside the GPU texture extraction.
set -u
REPO=/home/jubooz/landscape_signatures
LOG=$REPO/graph_pipeline/outputs/arch_varch/extraction_lane.log
CONDA=/home/jubooz/anaconda3/condabin/conda
exec >>"$LOG" 2>&1

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[varch-accept] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}
cd "$REPO"
notify "running arch acceptance on the finalized 25,145-frame v_arch (recovery after health-gate bug)"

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
notify "COMPLETE: arch acceptance + control -> outputs/flora_arch_gate/arch_within_band_report_{varch,nonarch_ctrl}.md. Marker: VARCH_LANE_DONE.marker"
