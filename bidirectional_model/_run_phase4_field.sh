#!/usr/bin/env bash
# Phase-4 "field recipe" go-sequence (user-approved 2026-07-06 "improve everything").
#
# What changes vs phase-3 (AUDIT_2026-07-06.md Addendum 3 lessons):
#   - MDN learned HEDGE component (--density-hedge): the model owns its own
#     "can't localize" mass -> held-out NLL bounded in training, not patched
#     post-hoc (phase-3 val NLL degraded monotonically after ~6k).
#   - best-val checkpoint tracking: best_val_loss.pt / best_val_nll.pt saved
#     automatically; the deliverable is a best-val ckpt, never blindly final.pt.
#   - WS2 supervision ON for the first time: --adaptive-geo-sigma (kernel
#     tighter where measured localizability is high), --spread-weight (density
#     spread ranked by s15), --edge-weight (WS2b edge preservation).
#   - co-association soft targets ON for the first time (--coassoc-weight,
#     native4096 snn_jaccard grid only — the mutual-graph runs fragment
#     into >56k communities and only dilute the co-association): sec.6.7.
#   - B=8192 (vectorized sampler; 4x harder contrastive task per step) and the
#     coords_hires spec (16 Fourier bands down to 500 m E) — the time-boxed
#     retrieval push.
#   - NO texture aux head (measured ~12% of null out-of-block in phase-3; the
#     L3 teacher extraction is the real texture route, queued separately).
#   - 25k steps x B=8192 = same 204.8M samples as phase-3's 100k x 2048.
#
# Sequence (fail-fast, Slack ping at every stop): GPU-free gate ->
# rebuild_artifacts -> floored spatial-split §6.3 gate + excl-1km variant ->
# train -> BIDIR_PHASE4_DONE.marker.
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
CKPT_DIR=$REPO/bidirectional_model/checkpoints/phase4_field
LOG=$CKPT_DIR/go.log
CONDA=/home/jubooz/anaconda3/condabin/conda

mkdir -p "$CKPT_DIR" "$REPO/bidirectional_model/eval"
exec >>"$LOG" 2>&1

export LANDSCAPE_VARIANT=7b
export REDUCTION_TAG=native4096

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[bidir-phase4] $1\"}" "$WEBHOOK_URL" >/dev/null || true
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
notify "gate open: GPU free — starting phase-4 go-sequence"
cd "$REPO"

# 1. rebuild_artifacts (F8 + provenance for the coords_hires spec + aux guards)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.rebuild_artifacts --spec coords_hires --aux
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at rebuild_artifacts (rc=$rc) — STOPPED"
    exit 1
fi
notify "step 1/3 rebuild_artifacts OK (variant=7b tag=native4096 spec=coords_hires)"

# 2. §6.3 gate — floored, leak-free spatial split (registered thresholds)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field \
    --space raw --n-ref 200000 --n-query 5000 --k 50 --bandwidth-m 5000 \
    --prior-floor-eps 0.05 \
    --out bidirectional_model/eval/field_report
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at eval_field (rc=$rc) — STOPPED"; exit 1; }
VERDICT=$(python3 - <<'EOF'
import json
r = json.load(open("bidirectional_model/eval/field_report.json"))
h = r["spaces"]["raw"]["headline_conditional_minus_prior"]
gain, frac = h["mean_gain_nats"], h["frac_queries_positive_gain"]
print(f"{'GO' if (gain > 0.1 and frac > 0.6) else 'NO-GO'} | floored raw gain {gain:.3f} nats, {frac*100:.1f}% positive")
EOF
)
echo "$VERDICT"
[[ "$VERDICT" != GO* ]] && { notify "§6.3 gate NO-GO ($VERDICT) — NOT training"; exit 1; }
notify "step 2/3 §6.3 probe PASSED ($VERDICT) — launching training"

# 3. Train: field recipe at B=8192
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.train \
    --spec coords_hires \
    --ckpt-dir bidirectional_model/checkpoints/phase4_field \
    --field-report bidirectional_model/eval/field_report.json \
    --embedding-hidden 3072 1536 768 \
    --context-hidden 1024 1024 1024 512 \
    --batch-size 8192 \
    --num-steps 25000 \
    --warmup-steps 1000 \
    --val-every 500 \
    --ckpt-every 2500 \
    --density-components 128 \
    --density-hidden 512 \
    --density-hedge \
    --adaptive-geo-sigma \
    --spread-weight 0.1 \
    --edge-weight 0.1 \
    --coassoc-weight 0.2 \
    --ensemble-glob "leiden_native4096_k100_snn_jaccard_*.npy"
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at train (rc=$rc) — see $LOG"
    exit 1
fi

touch "$GP/BIDIR_PHASE4_DONE.marker"
notify "COMPLETE: phase4_field trained (hedge MDN + WS2 terms + coassoc + B=8192 hires; best-val ckpts inside). Marker: BIDIR_PHASE4_DONE.marker"
