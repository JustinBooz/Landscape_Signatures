#!/usr/bin/env bash
# Phase-3 "scaled" retrain go-sequence (user-approved 2026-07-06, post-audit).
#
# Everything retrains on the FIXED code (AUDIT_2026-07-06.md addendum):
#   - spatial_block train/val split (2 km blocks, 1 km buffer) — leak-free default
#   - METRIC geo kernel (geo_sigma_m=2500 m, isotropic on the ground)
#   - true-fp32 logits + heads under bf16 autocast
#   - scaled towers so the model can actually exploit the 4096-D DINOv3 input:
#       image tower 4096 -> 3072 -> 1536 -> 768 -> 256 (was 1024 -> 512)
#       context tower 48 -> 1024 -> 1024 -> 1024 -> 512 -> 256 (was 512 -> 512)
#       MDN 128 components, hidden 512 (was 64 / 256)
#       + TextureHead ON (hidden 512, weight 0.5, WS4 texture aux, ~2.06M
#         supervised rows) — pattern composition as a load-bearing dimension
#     ~23M params (~4x phase-2), 100k steps (~28 epochs), B=2048.
#   NOTE: metrics are NOT comparable to phase-2 (different split + kernel).
#
# Sequence (fail-fast, Slack ping at every stop):
#   gate  : GPU free (no compute apps, <2 GiB) for 2 consecutive checks
#   step 1: rebuild_artifacts --aux   (F8 gate + fresh provenance stamp + the
#           global_index order guards run against every real aux parquet)
#   step 2: eval_field --space raw --prior-floor-eps 0.05
#           (§6.3 gate, NEW spatial_block split. The eps-floor repairs the
#           kNN-KDE's unbounded log-loss: the 2026-07-06 12:53 NO-GO was mean
#           -0.762 nats DESPITE median +1.51 / 73.5% positive / cluster lift
#           22.6x — a ~26% tail of confident regional misses, each costing
#           10-40 nats, no longer rescued by co-located twins. The floor bounds
#           a miss at log(0.05)=-3.0; a coverage-only field still gains ~0 and
#           fails. Registered thresholds unchanged: mean>0.1 AND frac>0.6.)
#   step 2b: eval_field --space raw --exclude-radius-m 1000 --prior-floor-eps 0.05
#           (generalization-only variant; HARD gate too — deliberately stricter
#           than the registered thresholds: training on a field that only beats
#           the prior via co-located twins would be building on sand)
#   step 3: train -> checkpoints/phase3_scaled/
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
CKPT_DIR=$REPO/bidirectional_model/checkpoints/phase3_scaled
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
            --data "{\"text\": \"[bidir-phase3] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

gpu_busy() {
    local used apps
    used=$(/usr/bin/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
    [ -z "${used:-}" ] && return 0                 # can't read GPU -> treat as busy
    [ "${used}" -ge 2048 ] && return 0
    [ "${apps:-0}" -gt 0 ] && return 0
    return 1
}

# ---------------------------------------------------------------------------
# GATE: GPU free for 2 consecutive checks (~4 min) — never stomp a running job
# ---------------------------------------------------------------------------
notify "queued: waiting for GPU free (poll 120s, 2 consecutive)"
cc=0
while true; do
    if gpu_busy; then cc=0; else cc=$((cc+1)); fi
    [ "$cc" -ge 2 ] && break
    sleep 120
done
notify "gate open: GPU free — starting phase-3 go-sequence"
cd "$REPO"

# ---------------------------------------------------------------------------
# 1. rebuild_artifacts (F8 gate + provenance stamp + aux order guards)
# ---------------------------------------------------------------------------
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.rebuild_artifacts --spec coords_only --aux
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at rebuild_artifacts (rc=$rc) — STOPPED before probe/train"
    exit 1
fi
notify "step 1/3 rebuild_artifacts OK (variant=7b tag=native4096 spec=coords_only)"

# ---------------------------------------------------------------------------
# 2. §6.3 probe — RAW space, NEW spatial_block split (checkpoint-free gate)
# ---------------------------------------------------------------------------
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field \
    --space raw --n-ref 200000 --n-query 5000 --k 50 --bandwidth-m 5000 \
    --prior-floor-eps 0.05 \
    --out bidirectional_model/eval/field_report
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at eval_field (rc=$rc) — STOPPED before train"
    exit 1
fi

# (system python3 on purpose — `conda run python -` does NOT forward heredoc
#  stdin; bit the phase-2 launch on 2026-06-12. Stdlib only.)
VERDICT=$(python3 - <<'EOF'
import json
r = json.load(open("bidirectional_model/eval/field_report.json"))
h = r["spaces"]["raw"]["headline_conditional_minus_prior"]
gain, frac = h["mean_gain_nats"], h["frac_queries_positive_gain"]
ok = gain > 0.1 and frac > 0.6
print(f"{'GO' if ok else 'NO-GO'} | spatial-split floored raw gain {gain:.3f} nats, {frac*100:.1f}% positive")
EOF
)
echo "$VERDICT"
if [[ "$VERDICT" != GO* ]]; then
    notify "§6.3 gate NO-GO ($VERDICT) — field coverage-dominated on the leak-free split; NOT training"
    exit 1
fi
notify "step 2/3 §6.3 probe PASSED ($VERDICT)"

# ---------------------------------------------------------------------------
# 2b. §6.3 probe, exclusion-radius variant (generalization-only; hard gate)
# ---------------------------------------------------------------------------
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field \
    --space raw --n-ref 200000 --n-query 5000 --k 50 --bandwidth-m 5000 \
    --exclude-radius-m 1000 --prior-floor-eps 0.05 \
    --out bidirectional_model/eval/field_report_excl1000
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at eval_field excl-1000 (rc=$rc) — STOPPED before train"
    exit 1
fi
VERDICT2=$(python3 - <<'EOF'
import json
r = json.load(open("bidirectional_model/eval/field_report_excl1000.json"))
h = r["spaces"]["raw"]["headline_conditional_minus_prior"]
gain, frac = h["mean_gain_nats"], h["frac_queries_positive_gain"]
dropped = h.get("n_queries_dropped_all_neighbors_excluded", 0)
ok = gain > 0.1 and frac > 0.6
print(f"{'GO' if ok else 'NO-GO'} | excl-1km raw gain {gain:.3f} nats, {frac*100:.1f}% positive, {dropped} q dropped")
EOF
)
echo "$VERDICT2"
if [[ "$VERDICT2" != GO* ]]; then
    notify "§6.3 exclusion-variant NO-GO ($VERDICT2) — gain was co-located-twin-driven; NOT training"
    exit 1
fi
notify "step 2b/3 §6.3 exclusion variant PASSED ($VERDICT2) — launching training"

# ---------------------------------------------------------------------------
# 3. Train: scaled backbone + density + texture head (phase-3)
#    Defaults carry: B=2048, lr 1e-3, geo_sigma_m=2500, split spatial_block,
#    density-weight 1.0, cluster-ce 0.3, K auto-resolved from native4096 (=116).
# ---------------------------------------------------------------------------
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.train \
    --spec coords_only \
    --ckpt-dir bidirectional_model/checkpoints/phase3_scaled \
    --field-report bidirectional_model/eval/field_report.json \
    --embedding-hidden 3072 1536 768 \
    --context-hidden 1024 1024 1024 512 \
    --density-components 128 \
    --density-hidden 512 \
    --texture-head --texture-weight 0.5 --texture-hidden 512 \
    --num-steps 100000 \
    --warmup-steps 2000 \
    --val-every 1000 \
    --ckpt-every 5000
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at train (rc=$rc) — see $LOG"
    exit 1
fi

touch "$GP/BIDIR_PHASE3_DONE.marker"
notify "COMPLETE: phase3_scaled trained (backbone 3072-1536-768 + ctx 4x1024/512 + MDN128 + texture head; ckpt: bidirectional_model/checkpoints/phase3_scaled). Marker: BIDIR_PHASE3_DONE.marker"
