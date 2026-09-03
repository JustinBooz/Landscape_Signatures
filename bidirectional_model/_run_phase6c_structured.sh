#!/usr/bin/env bash
# Phase-6c STRUCTURED SPHERE — SOURCE-RESIDUALIZED targets (2026-07-09)
# Fixes the 6b contradiction: the block target itself encoded source, so
# faithful supervision forced it in (source_adv_acc rose to 0.38). Now the
# blocks are supervised on source-RESIDUALIZED coords (linear source removed
# from the target: veg->chance, arch 0.54->0.25), so faithful prediction is
# source-invariant BY CONSTRUCTION; the λ-ramp adversary (lighter: w0.3 λmax2)
# is nonlinear cleanup. Uncertainty-weighted blocks retained. (project_semantic_subspaces.md #1, user 2026-07-09
# "Build it"). Makes vegetation & architecture first-class, controllable axes of
# the LEARNED representation:
#   - the 256-d joint sphere is carved into a veg block (dims 0-31), an arch block
#     (32-79) and a rest block; block heads read ONLY their slice and predict the
#     veg/arch SUBSPACE COORDS (dense aux), forcing that content into those dims;
#   - the arch block is masked to building-present frames + made SOURCE-INVARIANT
#     by a gradient-reversal adversary (2026-07-09 reorg showed the raw arch axis
#     splits by capture source — this strips it), so the arch axis carries regional
#     building CHARACTER, controllable/steerable, not built-ness + camera.
# Base recipe = phase-4/5 (hedge MDN, WS2a/b, coassoc, B=8192, coords_hires); the
# Phase-6b vs 6: block weights are LEARNED (Kendall-Gal uncertainty weighting +
# EMA scale-norm) instead of fixed 0.3/0.3; the source adversary is λ-RAMPED
# (0->3 DANN schedule) + weight 0.5, tuned to drive source_adv_acc -> chance
# (phase-6 plateaued at 0.30 vs 0.167). structured sphere replaces the aux heads (subsume
# them). Everything gated + Slack-notified; canonical untouched.
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
CKPT_DIR=$REPO/bidirectional_model/checkpoints/phase6c_structured
LOG=$CKPT_DIR/go.log
CONDA=/home/jubooz/anaconda3/condabin/conda

mkdir -p "$CKPT_DIR" "$REPO/bidirectional_model/eval/deliverables"
exec >>"$LOG" 2>&1
export LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 MALLOC_ARENA_MAX=2

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[bidir-phase6c] $1\"}" "$WEBHOOK_URL" >/dev/null || true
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
notify "gate open: GPU free — starting phase-6c (residualized targets)-sphere go-sequence"
cd "$REPO"

# 1. rebuild_artifacts (F8 + provenance + aux coverage incl. block targets)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.rebuild_artifacts --spec coords_hires --aux
rc=$?; [ $rc -ne 0 ] && { notify "FAILED rebuild_artifacts (rc=$rc)"; exit 1; }
notify "step 1/4 rebuild_artifacts OK"

# 2. §6.3 gate (floored, leak-free spatial split)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field --space raw --n-ref 200000 --n-query 5000 \
    --k 50 --bandwidth-m 5000 --prior-floor-eps 0.05 --out bidirectional_model/eval/field_report
rc=$?; [ $rc -ne 0 ] && { notify "FAILED eval_field (rc=$rc)"; exit 1; }
VERDICT=$(python3 - <<'EOF'
import json
h=json.load(open("bidirectional_model/eval/field_report.json"))["spaces"]["raw"]["headline_conditional_minus_prior"]
g,f=h["mean_gain_nats"],h["frac_queries_positive_gain"]
print(f"{'GO' if (g>0.1 and f>0.6) else 'NO-GO'} | {g:.3f} nats {f*100:.1f}% pos")
EOF
)
echo "$VERDICT"
[[ "$VERDICT" != GO* ]] && { notify "§6.3 NO-GO ($VERDICT) — NOT training"; exit 1; }
notify "step 2/4 §6.3 PASSED ($VERDICT) — training structured sphere"

# 3. Train: phase-4/5 recipe + STRUCTURED SPHERE (blocks replace texture/arch aux heads)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.train \
    --spec coords_hires \
    --ckpt-dir bidirectional_model/checkpoints/phase6c_structured \
    --field-report bidirectional_model/eval/field_report.json \
    --embedding-hidden 3072 1536 768 \
    --context-hidden 1024 1024 1024 512 \
    --batch-size 8192 --num-steps 25000 --warmup-steps 1000 \
    --val-every 500 --ckpt-every 2500 \
    --density-components 128 --density-hidden 512 --density-hedge \
    --adaptive-geo-sigma --spread-weight 0.1 --edge-weight 0.1 \
    --coassoc-weight 0.2 --ensemble-glob "leiden_native4096_k100_snn_jaccard_*.npy" \
    --structured-sphere --veg-block-dims 32 --arch-block-dims 48 \
    --veg-block-weight 1.0 --arch-block-weight 1.0 --uncertainty-weight-blocks \
    --source-adv-weight 0.3 --source-adv-lambda-ramp --source-adv-lambda-max 2.0 \
    --residualize-source-targets
rc=$?; [ $rc -ne 0 ] && { notify "FAILED train (rc=$rc) — see $LOG"; exit 1; }
notify "step 3/4 training complete — in-lane evaluation"

# 4. In-lane eval on the calibration-optimal checkpoint
BEST=bidirectional_model/checkpoints/phase6c_structured/best_val_nll.pt
[ -f "$BEST" ] || BEST=bidirectional_model/checkpoints/phase6c_structured/final.pt
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field_deliverables --ckpt "$BEST" \
    --out bidirectional_model/eval/deliverables/field_deliverables_phase6c
rc=$?; [ $rc -ne 0 ] && { notify "FAILED deliverables (rc=$rc)"; exit 1; }

SUMMARY=$(python3 - <<'EOF'
import json, glob
d=json.load(open("bidirectional_model/eval/deliverables/field_deliverables_phase6c.json"))
h,m,c=d["mdn_conditional_minus_prior"],d["mode_localization"],d["hpd_calibration"]
# final source-adversary accuracy from the metrics log (LOW = source stripped)
val=[json.loads(l) for l in open("bidirectional_model/checkpoints/phase6c_structured/metrics.jsonl") if '"val"' in l]
sa=[v.get("metric/source_adv_acc") for v in val if v.get("metric/source_adv_acc")==v.get("metric/source_adv_acc")]
vb=[v.get("loss/veg_block") for v in val if v.get("loss/veg_block")==v.get("loss/veg_block")]
ab=[v.get("loss/arch_block") for v in val if v.get("loss/arch_block")==v.get("loss/arch_block")]
print(f"MDN gain {h['mean_gain_nats']:+.2f} nats | mode err {m['median_mode_error_km']:.1f} km | "
      f"cov@90 {c['coverage_at_nominal_90']:.2f} | source_adv_acc {sa[-1] if sa else float('nan'):.3f} "
      f"(chance 0.167, low=stripped) | veg_block {vb[-1] if vb else float('nan'):.3f} "
      f"arch_block {ab[-1] if ab else float('nan'):.3f}")
EOF
)
touch "$GP/BIDIR_PHASE6C_DONE.marker"
notify "COMPLETE phase6c_structured. $SUMMARY. Ckpt: $BEST. Marker: BIDIR_PHASE6C_DONE.marker"
