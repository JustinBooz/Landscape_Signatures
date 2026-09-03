#!/usr/bin/env bash
# Phase-5 "architecture" lane (user-approved 2026-07-06: "identical head for
# buildings" + "proceed automatically without our intervention").
#
# ONE variable changes vs phase-4: the ARCH aux head is ON (z_img -> building
# year / log densities / log footprint, 1.6M supervised rows from geodata —
# needs NO extraction; the recoverability gate showed building year is the
# strongest beyond-geography signal measured, skill 0.24-0.33 p~0). Everything
# else = the phase-4 field recipe (hedge MDN, WS2a/b, coassoc, B=8192,
# coords_hires) so attribution stays clean.
#
# FULLY AUTONOMOUS: gate = BOTH extraction lanes ended (units inactive) + GPU
# free, so it runs strictly after bidir-vtexture and bidir-varch regardless of
# their success; then rebuild -> §6.3 floored gate -> train -> IN-LANE
# EVALUATION (deliverables on best_val_nll + joint-space floored probe) ->
# Slack summary with the headline numbers. No human step anywhere.
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
CKPT_DIR=$REPO/bidirectional_model/checkpoints/phase5_arch
LOG=$CKPT_DIR/go.log
CONDA=/home/jubooz/anaconda3/condabin/conda

mkdir -p "$CKPT_DIR" "$REPO/bidirectional_model/eval/deliverables"
exec >>"$LOG" 2>&1

export LANDSCAPE_VARIANT=7b
export REDUCTION_TAG=native4096

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[bidir-phase5] $1\"}" "$WEBHOOK_URL" >/dev/null || true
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

lanes_ended() {
    systemctl --user is-active --quiet bidir-vtexture.service && return 1
    systemctl --user is-active --quiet bidir-varch.service && return 1
    return 0
}

notify "queued: waiting for both extraction lanes to end + GPU free (poll 300s)"
while true; do
    if lanes_ended && ! gpu_busy; then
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
notify "gate open: extraction lanes ended + GPU free — starting phase-5 go-sequence"
cd "$REPO"

# 1. rebuild_artifacts (provenance + ALL aux order guards incl. the new arch target)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.rebuild_artifacts --spec coords_hires --aux
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at rebuild_artifacts (rc=$rc) — STOPPED"; exit 1; }
notify "step 1/4 rebuild_artifacts OK"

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
notify "step 2/4 §6.3 probe PASSED ($VERDICT) — training"

# 3. Train: phase-4 recipe + ARCH head (the one new variable)
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.train \
    --spec coords_hires \
    --ckpt-dir bidirectional_model/checkpoints/phase5_arch \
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
    --ensemble-glob "leiden_native4096_k100_snn_jaccard_*.npy" \
    --arch-head --arch-weight 0.5
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at train (rc=$rc) — see $LOG"; exit 1; }
notify "step 3/4 training complete — running in-lane evaluation"

# 4. IN-LANE EVALUATION on the calibration-optimal checkpoint
BEST=bidirectional_model/checkpoints/phase5_arch/best_val_nll.pt
[ -f "$BEST" ] || BEST=bidirectional_model/checkpoints/phase5_arch/final.pt
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field_deliverables \
    --ckpt "$BEST" \
    --out bidirectional_model/eval/deliverables/field_deliverables_phase5
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at deliverables eval (rc=$rc) — training done, eval incomplete"; exit 1; }
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field \
    --space joint --ckpt "$BEST" \
    --n-ref 200000 --n-query 5000 --k 50 --bandwidth-m 5000 \
    --prior-floor-eps 0.05 \
    --out bidirectional_model/eval/field_report_joint_phase5
rc=$?
[ $rc -ne 0 ] && { notify "FAILED at joint probe (rc=$rc) — deliverables done"; exit 1; }

SUMMARY=$(python3 - <<'EOF'
import json
d = json.load(open("bidirectional_model/eval/deliverables/field_deliverables_phase5.json"))
j = json.load(open("bidirectional_model/eval/field_report_joint_phase5.json"))["spaces"]["joint"]
h, m, c = d["mdn_conditional_minus_prior"], d["mode_localization"], d["hpd_calibration"]
s = d["spread_vs_localizability"]
jh = j["headline_conditional_minus_prior"]
print(
    f"MDN gain {h['mean_gain_nats']:+.2f} nats ({h['frac_queries_positive_gain']*100:.0f}% pos) | "
    f"mode err {m['median_mode_error_km']:.1f} km | cov@90 {c['coverage_at_nominal_90']:.2f} | "
    f"spread-rho {s['spearman_rho']:+.2f} | joint kNN gain {jh['mean_gain_nats']:+.2f} "
    f"(vs phase-4: +1.73 / 20.2 km / 0.70 / -0.43 / +2.00)"
)
EOF
)
touch "$GP/BIDIR_PHASE5_DONE.marker"
notify "COMPLETE: phase5_arch trained + evaluated. $SUMMARY. Ckpt: $BEST. Marker: BIDIR_PHASE5_DONE.marker"
