#!/usr/bin/env bash
# Queued bidirectional-model go-sequence (user-approved 2026-06-10 evening).
#
# Waits for Stage B (VLM region captioning + its synthesis) to fully finish,
# then runs the registered go-sequence for the post-F8 backbone+density run:
#   gate  : STAGE_B_DONE.marker + region-caption artifacts healthy
#           + stage-b.service inactive + GPU free
#   step 1: rebuild_artifacts  (F8 gate inside; refits encoder caches + stamp)
#   step 2: eval_field --space raw   (§6.3 landscape-vs-coverage probe;
#           raw space = checkpoint-free, so the gate cannot lean on the
#           stale pre-F8 phase-1 checkpoint)
#   step 3: train  (backbone + MDN density head + cluster CE on native4096
#           K=116; train.py re-validates the §6.3 report itself)
#
# Fail-fast at every step with a Slack webhook; a failed §6.3 gate STOPS the
# lane — training never starts on a coverage-dominated field.
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
CKPT_DIR=$REPO/bidirectional_model/checkpoints/phase2_postF8
LOG=$CKPT_DIR/go.log
CONDA=/home/jubooz/anaconda3/condabin/conda
VLM_DIR=$GP/outputs/vlm_characterization

mkdir -p "$CKPT_DIR" "$REPO/bidirectional_model/eval"
exec >>"$LOG" 2>&1

export LANDSCAPE_VARIANT=7b
export REDUCTION_TAG=native4096

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[bidir-go] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

gpu_used_mib() {
    /usr/bin/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1
}

# ---------------------------------------------------------------------------
# GATE: Stage B fully done + GPU free
# ---------------------------------------------------------------------------
notify "queued: waiting for STAGE_B_DONE + stage-b exit + GPU free (poll 300s)"
while true; do
    if [ -f "$GP/STAGE_B_DONE.marker" ] \
        && ! systemctl --user is-active --quiet stage-b.service 2>/dev/null; then
        used=$(gpu_used_mib)
        if [ -n "$used" ] && [ "$used" -lt 2048 ]; then
            break
        fi
    fi
    sleep 300
done
sleep 120  # settle window (let the watchdog see the clean exit)

# Health gate on ARTIFACTS, not the marker (a marker can fire on a lane that
# finished with failures): require >=2 region-caption files, each >=9000 entries.
# NOTE: system python3 on purpose — `conda run python -` does NOT forward stdin,
# so a heredoc through it runs an EMPTY script (bit us 2026-06-12). Stdlib only.
HEALTH=$(python3 - <<'EOF'
import glob, json, sys
files = sorted(glob.glob("/home/jubooz/landscape_signatures/graph_pipeline/outputs/vlm_characterization/region_captions_*.json"))
ok, msgs = True, []
if len(files) < 2:
    ok = False
    msgs.append(f"only {len(files)} region_captions_*.json files: {files}")
for f in files:
    try:
        n = len(json.load(open(f)))
    except Exception as e:
        ok, n = False, f"unreadable ({e})"
    msgs.append(f"{f.rsplit('/',1)[-1]}: {n}")
    if isinstance(n, int) and n < 9000:
        ok = False
print(("OK" if ok else "FAIL") + " | " + "; ".join(msgs))
EOF
)
echo "$HEALTH"
if [[ "$HEALTH" != OK* ]]; then
    notify "health gate FAILED ($HEALTH) — NOT launching; investigate Stage B"
    exit 1
fi
notify "gate open: Stage B done + healthy ($HEALTH), GPU free — starting go-sequence"

cd "$REPO"

# ---------------------------------------------------------------------------
# 1. rebuild_artifacts (post-F8 encoder caches + provenance stamp)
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
# 2. §6.3 probe — RAW space only (checkpoint-free gate evidence)
# ---------------------------------------------------------------------------
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.eval_field \
    --space raw --n-ref 200000 --n-query 5000 --k 50 --bandwidth-m 5000 \
    --out bidirectional_model/eval/field_report
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at eval_field (rc=$rc) — STOPPED before train"
    exit 1
fi

# (system python3 — same conda-run-stdin pitfall as the health gate above)
VERDICT=$(python3 - <<'EOF'
import json
r = json.load(open("bidirectional_model/eval/field_report.json"))
h = r["spaces"]["raw"]["headline_conditional_minus_prior"]
gain, frac = h["mean_gain_nats"], h["frac_queries_positive_gain"]
ok = gain > 0.1 and frac > 0.6
print(f"{'GO' if ok else 'NO-GO'} | raw gain {gain:.3f} nats, {frac*100:.1f}% queries positive")
EOF
)
echo "$VERDICT"
if [[ "$VERDICT" != GO* ]]; then
    notify "§6.3 gate NO-GO ($VERDICT) — field is coverage-dominated; NOT training"
    exit 1
fi
notify "step 2/3 §6.3 probe PASSED ($VERDICT) — launching training"

# ---------------------------------------------------------------------------
# 3. Train: backbone + density head (post-F8 phase-2 run)
#    Defaults carry: B=2048, 50k steps, geo_sigma=0.01, density-weight=1.0,
#    cluster-ce-weight=0.3, K auto-resolved from native4096 labels (=116).
# ---------------------------------------------------------------------------
$CONDA run --no-capture-output -n baukultur_vpr \
    python -m bidirectional_model.train \
    --spec coords_only \
    --ckpt-dir bidirectional_model/checkpoints/phase2_postF8 \
    --field-report bidirectional_model/eval/field_report.json
rc=$?
if [ $rc -ne 0 ]; then
    notify "FAILED at train (rc=$rc) — see $LOG"
    exit 1
fi

touch "$GP/BIDIR_PHASE2_DONE.marker"
notify "COMPLETE: phase2_postF8 backbone+density trained (ckpt: bidirectional_model/checkpoints/phase2_postF8). Marker: BIDIR_PHASE2_DONE.marker"
