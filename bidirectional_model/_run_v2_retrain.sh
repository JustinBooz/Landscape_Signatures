#!/usr/bin/env bash
# ============================================================================
# BIDIRECTIONAL MODEL — v2 RETRAIN LANE (v2/DEFERRED_BACKLOG.md §B2, 2026-07-16)
# ============================================================================
# Retrains the continuous landscape-signature field on the Dataset-v2 corpus
# (LANDSCAPE_VARIANT=7b_v2 -> graph_pipeline/outputs_v2_7b, N2≈13.8M), folding
# in the three §B2 items that were designed-but-off in v1:
#
#   1. MDN density calibration (cov@90 ~0.69 -> target 0.90, the standing open
#      item): the in-training interval-coverage term (train.py
#      --cov-calib-weight -> loss.coverage_calibration_loss; default 0.0 =
#      byte-identical objective) PLUS the standalone post-hoc variance-
#      temperature scaler (eval_field --fit-sigma-temp, alias of
#      --calibrate-density) with before/after cov@50/90 in the deliverables.
#   2. phase-6b/6c fold-in: the structured-sphere retrain adopts the 6c recipe
#      (learned Kendall-Gal block weights via --uncertainty-weight-blocks +
#      λ-ramped source adversary on SOURCE-RESIDUALIZED block targets:
#      --source-adv-weight 0.3 --source-adv-lambda-ramp
#      --source-adv-lambda-max 2.0 --residualize-source-targets) and runs the
#      eval_field_deliverables pass 6b/6c never got, so the recipe is
#      promoted/rejected on numbers (rule pre-stated in V2_RETRAIN_PLAN.md §5).
#   3. StabilityHead ON: --stability-head --stability-weight 0.1 is the
#      default-on v2 choice (built+wired since phase-4, never enabled;
#      leakage-safe z_img-only; turns the s07g continuum verdict into a
#      queryable per-image core-vs-boundary transition score).
#
# Chain (STRICTLY SEQUENTIAL; every stage gated on real artifacts via test -s,
# never on markers):
#   0 preflight          v2 inputs certified (manifest.parquet,
#                        embeddings_normed.mmap, V2_ALIGNMENT_ATTESTED.marker,
#                        reference+ensemble Leiden labels, sidecars, s15/s16
#                        aux) and every v1 path REFUSED
#   1 caches + splits    rebuild_artifacts refits the encoder caches from the
#                        v2 manifest (provenance-stamped, keyed *_7b_v2); the
#                        train/val split is the buffered spatial_block mode,
#                        derived deterministically in-train (seeded; no split
#                        file on disk) — every training stage passes
#                        --split-mode spatial_block explicitly
#   2 §6.3 field gate    eval_field prior-floor probe on the raw space; the
#                        driver STOPS unless the field_report.json verdict is
#                        GO (train.check_field_gate re-checks the same file)
#   3 backbone           phase1-equivalent contrastive dual-encoder (path
#                        validator at default capacity before the big recipes)
#   4 field recipe       phase-4 recipe + co-association over the V2 native
#                        Leiden ensemble (the PLAIN baseline for promote/reject)
#   5 structured (6c)    subspace pre-steps (build_semantic_subspaces ->
#                        precompute_block_targets -> residualize_block_targets,
#                        all on v2) then the 6c retrain + StabilityHead +
#                        coverage-calibration term
#   6 deliverables       eval_field_deliverables on BOTH checkpoints, the
#                        post-hoc sigma-temperature (cov@90 before/after) on
#                        both, the joint §6.3 probe on the candidate, and the
#                        promote/reject verdict table
#
# LAUNCH — MANUAL ONLY, never from another script/watcher (user go required;
# needs the v2 corpus + canonical v2 clustering + s15/s16 on disk, see
# V2_RETRAIN_PLAN.md HOLD). Never foreground/nohup (dies with the session):
#   systemd-run --user --unit=bidir-v2-retrain -p ManagedOOMPreference=avoid \
#       bash /home/jubooz/landscape_signatures/bidirectional_model/_run_v2_retrain.sh
#
# DRY RUN (CPU-only, safe anytime — prints the resolved plan, runs nothing):
#   bash /home/jubooz/landscape_signatures/bidirectional_model/_run_v2_retrain.sh --dry-run
#
# Resume: relaunch the unit — every stage skips when its artifact already
# exists (test -s), so a killed lane continues where it stopped.
# Logs: bidirectional_model/v2_retrain_logs/driver.log (appended per launch).
# ============================================================================
set -euo pipefail

REPO=/home/jubooz/landscape_signatures
BM=$REPO/bidirectional_model
LOGDIR=$BM/v2_retrain_logs
CONDA=/home/jubooz/anaconda3/condabin/conda
PY=( "$CONDA" run --no-capture-output -n baukultur_vpr python )
# The interactive profile wraps grep with ugrep (different empty-input -q/-c
# exit semantics); functions don't reach systemd units — pin GNU grep.
GREP=/usr/bin/grep

DRY=0
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        *) echo "unknown argument: $a (only --dry-run is supported)" >&2; exit 2 ;;
    esac
done

# ---- v2 variant routing (REFUSES v1) ---------------------------------------
export LANDSCAPE_VARIANT=${LANDSCAPE_VARIANT:-7b_v2}
# v2 contract: REDUCTION_TAG must be exported explicitly on EVERY invocation
# (config.active_reduction_tag raises when unset under *_v2 — WSF_READINESS B2).
export REDUCTION_TAG=${REDUCTION_TAG:-native4096}
export MALLOC_ARENA_MAX=2
case "$LANDSCAPE_VARIANT" in
    *_v2) : ;;
    *) echo "FATAL: LANDSCAPE_VARIANT='$LANDSCAPE_VARIANT' is not a *_v2 variant" \
            "— this is the v2 retrain lane; it refuses v1 inputs." >&2
       exit 2 ;;
esac
if [ "${BIDIR_SKIP_ALIGNMENT_GATE:-0}" = "1" ]; then
    echo "FATAL: BIDIR_SKIP_ALIGNMENT_GATE=1 is set — the forensics escape hatch" \
         "must never be active for a training lane." >&2
    exit 2
fi

# Resolve the variant OUTPUT_DIR through graph_pipeline/config (the single
# source of truth; honors any V2_MILESTONE suffix normalization).
OUT=$("${PY[@]}" - <<'EOF'
import sys
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import config as gp
print(gp.OUTPUT_DIR)
EOF
)
# REFUSE v1: every pipeline input below derives from $OUT; if it is not an
# outputs_v2_* dir (e.g. graph_pipeline/outputs/), nothing may proceed.
case "$OUT" in
    "$REPO"/graph_pipeline/outputs_v2_*) : ;;
    *) echo "FATAL: OUTPUT_DIR resolves to '$OUT', not an outputs_v2_* dir —" \
            "refusing (v1 inputs are forbidden in this lane)." >&2
       exit 2 ;;
esac

# Tunables (documented defaults — V2_RETRAIN_PLAN.md; env-overridable)
STABILITY_WEIGHT=${BIDIR_V2_STABILITY_WEIGHT:-0.1}
COV_CALIB_WEIGHT=${BIDIR_V2_COV_CALIB_WEIGHT:-0.1}   # 0.0 = in-training term off (post-hoc scaler still runs)
ENSEMBLE_GLOB="leiden_${REDUCTION_TAG}_k100_snn_jaccard_*.npy"

CKPT1=$BM/checkpoints/v2_phase1_backbone
CKPT4=$BM/checkpoints/v2_phase4_field
CKPT6=$BM/checkpoints/v2_phase6c_structured
EVAL=$BM/eval/v2
FIELD_REPORT=$EVAL/field_report.json
SUB=$OUT/subspaces

mkdir -p "$LOGDIR" "$CKPT1" "$CKPT4" "$CKPT6" "$EVAL"
if [ "$DRY" = 0 ]; then
    exec >>"$LOGDIR/driver.log" 2>&1
fi

WEBHOOK_URL=$($GREP -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'" || true)
say() { echo "[$(date '+%F %T')] $*"; }
notify() {
    say "$1"
    if [ "$DRY" = 0 ] && [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[bidir-v2-retrain] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}
die() { notify "FAILED: $1 — STOPPED (stages are artifact-gated; fix and relaunch the unit to resume)"; exit 1; }
have() { test -s "$1"; }           # artifact gate: exists AND non-empty
run() {                            # execute, or print the exact command under --dry-run
    if [ "$DRY" = 1 ]; then
        printf '    would run:'; printf ' %q' "$@"; printf '\n'
    else
        "$@"
    fi
}

gpu_busy() {
    local used apps
    used=$(/usr/bin/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || true)
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | $GREP -vi gnome-remote-desktop | $GREP -vE '^\s*$' | wc -l || true)
    [ -z "${used:-}" ] && return 0
    [ "${used}" -ge 2048 ] && return 0
    [ "${apps:-0}" -gt 0 ] && return 0
    return 1
}
wait_gpu() {
    [ "$DRY" = 1 ] && { say "  (dry-run: would wait for a free GPU before '$1')"; return 0; }
    [ "${BIDIR_V2_SKIP_GPU_WAIT:-0}" = "1" ] && return 0
    notify "waiting for GPU free before '$1' (poll 120s, 2 consecutive)"
    local cc=0
    while true; do
        if gpu_busy; then cc=0; else cc=$((cc+1)); fi
        [ "$cc" -ge 2 ] && break
        sleep 120
    done
}

cd "$REPO"
notify "lane start (dry_run=$DRY): variant=$LANDSCAPE_VARIANT tag=$REDUCTION_TAG out=$OUT stability_w=$STABILITY_WEIGHT cov_calib_w=$COV_CALIB_WEIGHT"

# ============================================================================
# Stage 0 — preflight: certify the v2 inputs, refuse v1 (read-only, CPU)
# ============================================================================
say "== stage 0/6: preflight (v2 inputs; report-only under --dry-run) =="
BIDIR_V2_PREFLIGHT_REPORT_ONLY=$DRY "${PY[@]}" - <<'EOF' || die "preflight (v2 inputs not certified)"
import glob, json, os, sys
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import config as gp

report_only = os.environ.get("BIDIR_V2_PREFLIGHT_REPORT_ONLY", "0") == "1"
out = gp.OUTPUT_DIR
print(f"[preflight] variant={gp.VARIANT} tag={gp.active_reduction_tag()} out={out}")

# REFUSE v1: never read or write a v1 canonical dir from this lane.
v1_dirs = {os.path.join(gp.BASE_DIR, d) for d in
           ("outputs", "outputs_vith16plus", "outputs_vjepa2")}
if out in v1_dirs or not gp.VARIANT.endswith("_v2"):
    sys.exit(f"FATAL: variant {gp.VARIANT!r} / out {out} is v1; refusing.")

fail = []
def need(path, why):
    ok = os.path.exists(path) and (os.path.isdir(path) or os.path.getsize(path) > 0)
    print(f"[preflight]   {'OK     ' if ok else 'MISSING'} {path}")
    if not ok:
        fail.append(f"  MISSING {path}\n    -> {why}")

need(gp.manifest_path(),
     "the v2 manifest (built by scripts/archive_ingestion/build_corrected_manifest.py, NOT s01)")
need(os.path.join(out, "V2_ALIGNMENT_ATTESTED.marker"),
     "the v2 alignment certificate (generation-scoped replacement for "
     "META_ALIGNMENT_REPAIRED; written after the D16 crop audits + image_uid "
     "sidecar re-join validation — data.require_alignment_repair hard-gates on it)")
need(gp.normed_embeddings_path(), "the s02 L2-normed embedding memmap")
need(gp.normed_embeddings_shape_path(), "the s02 shape sidecar")
need(gp.leiden_labels_path_tag(gp.active_reduction_tag(), gp.REF_K, gp.REF_GRAPH,
                               gp.REF_RES, gp.REF_SEED),
     "the reference Leiden labels (canonical raw clustering on v2)")
need(os.path.join(out, "geodata_enriched.parquet"), "geodata sidecar (re-keyed to v2)")
need(os.path.join(out, "labes", "labes_enriched.parquet"), "LABES sidecar (re-keyed to v2)")
need(os.path.join(out, "localizability_per_image.parquet"),
     "WS2a s15 localizability (field recipe: --adaptive-geo-sigma + --spread-weight)")
need(os.path.join(out, "gradient_per_image.parquet"),
     "WS2b s16 gradient field (field recipe: --edge-weight)")

ens = sorted(glob.glob(os.path.join(
    out, f"leiden_{gp.active_reduction_tag()}_k100_snn_jaccard_*.npy")))
print(f"[preflight]   partition ensemble: {len(ens)} native snn_jaccard Leiden runs")
if len(ens) < 2:
    fail.append(f"  ENSEMBLE too thin: {len(ens)} runs in {out} "
                f"(need >=2 for a meaningful co-association target)")

if not fail:
    import pyarrow.parquet as pq
    n_manifest = pq.read_metadata(gp.manifest_path()).num_rows
    with open(gp.normed_embeddings_shape_path()) as f:
        shape = json.load(f)
    n_mm = shape["shape"][0] if isinstance(shape, dict) else shape[0]
    if n_manifest != n_mm:
        fail.append(f"  ROW MISMATCH: manifest {n_manifest:,} vs memmap {n_mm:,}")
    else:
        print(f"[preflight] rows: {n_manifest:,} (manifest == memmap; v2 row space)")

if fail:
    msg = ("preflight: the v2 corpus is not ready for the retrain lane:\n"
           + "\n".join(fail))
    if report_only:
        print(msg)
        print("[preflight] (dry-run: reporting only, not failing)")
    else:
        sys.exit(msg)
else:
    print("[preflight] OK")
EOF
notify "stage 0/6 preflight done"

# ============================================================================
# Stage 1 — rebuild encoder caches from the V2 manifest (keyed *_7b_v2)
# ============================================================================
# Splits: no artifact — train.py derives the buffered spatial_block split
# deterministically (seeded) from the manifest at run start; every training
# stage below passes --split-mode spatial_block explicitly.
say "== stage 1/6: encoder caches (rebuild_artifacts, spec=coords_hires) =="
if have "$BM/data_artifacts/standardizer_${LANDSCAPE_VARIANT}.json" \
   && have "$BM/data_artifacts/categoricals_${LANDSCAPE_VARIANT}.json" \
   && have "$BM/data_artifacts/provenance_${LANDSCAPE_VARIANT}.json"; then
    say "  caches for $LANDSCAPE_VARIANT exist — skipping (provenance gate in train.py re-verifies)"
else
    run "${PY[@]}" -m bidirectional_model.rebuild_artifacts --spec coords_hires \
        || die "rebuild_artifacts"
fi
notify "stage 1/6 encoder caches ready"

# ============================================================================
# Stage 2 — §6.3 landscape-vs-coverage gate (floored, leak-free spatial split)
# ============================================================================
# GO rule = train.check_field_gate's: mean gain > 0.1 nats AND > 60% of
# queries with positive gain, on the raw space. NO-GO stops the lane.
say "== stage 2/6: §6.3 field gate (prior-floor probe; STOPS unless GO) =="
verdict_63() {
    FIELD_REPORT_JSON=$FIELD_REPORT "${PY[@]}" - <<'EOF'
import json, os, sys
p = os.environ["FIELD_REPORT_JSON"]
try:
    h = json.load(open(p))["spaces"]["raw"]["headline_conditional_minus_prior"]
except Exception as e:
    print(f"NO-REPORT | {e}"); sys.exit(0)
g, f = h["mean_gain_nats"], h["frac_queries_positive_gain"]
print(f"{'GO' if (g > 0.1 and f > 0.6) else 'NO-GO'} | {g:.3f} nats {f*100:.1f}% pos")
EOF
}
if [ "$DRY" = 1 ]; then
    run "${PY[@]}" -m bidirectional_model.eval_field \
        --space raw --split spatial_block --n-ref 200000 --n-query 5000 --k 50 \
        --bandwidth-m 5000 --prior-floor-eps 0.05 --out "$EVAL/field_report"
    say "  (dry-run: would then STOP unless field_report.json reads GO)"
else
    V=$(verdict_63)
    if [[ "$V" == GO* ]]; then
        notify "stage 2/6 §6.3 gate: existing v2 report already GO ($V) — skipping recompute"
    else
        wait_gpu "§6.3 gate"
        run "${PY[@]}" -m bidirectional_model.eval_field \
            --space raw --split spatial_block --n-ref 200000 --n-query 5000 --k 50 \
            --bandwidth-m 5000 --prior-floor-eps 0.05 --out "$EVAL/field_report" \
            || die "eval_field (§6.3 gate run)"
        V=$(verdict_63)
        say "  §6.3 verdict: $V"
        [[ "$V" == GO* ]] || die "§6.3 gate NO-GO ($V) — the v2 raw field is coverage-dominated; NOT training"
        notify "stage 2/6 §6.3 gate PASSED ($V)"
    fi
fi

# ============================================================================
# Stage 3 — phase1-equivalent backbone (path validator, default capacity)
# ============================================================================
say "== stage 3/6: backbone (contrastive dual-encoder, coords_only) =="
if have "$CKPT1/final.pt"; then
    say "  $CKPT1/final.pt exists — skipping"
else
    wait_gpu "backbone"
    run "${PY[@]}" -m bidirectional_model.train \
        --spec coords_only --split-mode spatial_block \
        --ckpt-dir "$CKPT1" \
        --field-report "$FIELD_REPORT" \
        --batch-size 2048 --num-steps 20000 --warmup-steps 1000 \
        --val-every 500 --ckpt-every 2500 \
        || die "train (v2_phase1_backbone)"
fi
notify "stage 3/6 backbone done"

# ============================================================================
# Stage 4 — field recipe + coassoc over the V2 native ensemble (PLAIN baseline)
# ============================================================================
say "== stage 4/6: field recipe (phase-4 recipe + coassoc; the plain baseline) =="
if have "$CKPT4/final.pt"; then
    say "  $CKPT4/final.pt exists — skipping"
else
    wait_gpu "field recipe"
    run "${PY[@]}" -m bidirectional_model.train \
        --spec coords_hires --split-mode spatial_block \
        --ckpt-dir "$CKPT4" \
        --field-report "$FIELD_REPORT" \
        --embedding-hidden 3072 1536 768 \
        --context-hidden 1024 1024 1024 512 \
        --batch-size 8192 --num-steps 25000 --warmup-steps 1000 \
        --val-every 500 --ckpt-every 2500 \
        --density-components 128 --density-hidden 512 --density-hedge \
        --adaptive-geo-sigma --spread-weight 0.1 --edge-weight 0.1 \
        --coassoc-weight 0.2 --ensemble-glob "$ENSEMBLE_GLOB" \
        || die "train (v2_phase4_field)"
fi
notify "stage 4/6 field recipe done (plain baseline)"

# ============================================================================
# Stage 5 — structured sphere: 6c pre-steps, then 6c + StabilityHead + cov-calib
# ============================================================================
say "== stage 5/6: structured sphere (6c recipe + stability + cov-calib) =="
# 5a. subspace projectors (need the v2 crop-and-re-embed channel deltas from
#     the separate, GPU-heavy extract_vtexture / extract_varch lanes — this
#     driver does NOT launch them).
if have "$SUB/B_veg.npy" && have "$SUB/B_arch_perp.npy" && have "$SUB/z_mean.npy"; then
    say "  5a subspace projectors exist — skipping"
else
    if [ "$DRY" = 0 ] && { ! have "$OUT/flora_vflora/v_flora.npy" || ! have "$OUT/arch_varch/v_arch.npy"; }; then
        die "subspace projectors need the v2 channel extractions (flora_vflora/v_flora.npy + arch_varch/v_arch.npy in $OUT). Run the extract_vtexture / extract_varch lanes on the v2 corpus first — this driver does not launch them"
    fi
    run "${PY[@]}" -m bidirectional_model.build_semantic_subspaces \
        || die "build_semantic_subspaces"
fi
# 5b. dense block targets (N-aligned npy).
if have "$SUB/veg_coords.npy" && have "$SUB/arch_coords.npy" \
   && have "$SUB/arch_present.npy" && have "$SUB/source_id.npy"; then
    say "  5b block targets exist — skipping"
else
    run "${PY[@]}" -m bidirectional_model.precompute_block_targets \
        || die "precompute_block_targets"
fi
# 5c. 6c source-residualized targets.
if have "$SUB/veg_coords_resid.npy" && have "$SUB/arch_coords_resid.npy"; then
    say "  5c residualized targets exist — skipping"
else
    run "${PY[@]}" -m bidirectional_model.residualize_block_targets \
        || die "residualize_block_targets"
fi
# 5d. the retrain itself (6c flags verbatim from _run_phase6c_structured.sh,
#     plus the two v2 enables: StabilityHead + the coverage-calibration term).
if have "$CKPT6/final.pt"; then
    say "  $CKPT6/final.pt exists — skipping"
else
    wait_gpu "structured retrain"
    run "${PY[@]}" -m bidirectional_model.train \
        --spec coords_hires --split-mode spatial_block \
        --ckpt-dir "$CKPT6" \
        --field-report "$FIELD_REPORT" \
        --embedding-hidden 3072 1536 768 \
        --context-hidden 1024 1024 1024 512 \
        --batch-size 8192 --num-steps 25000 --warmup-steps 1000 \
        --val-every 500 --ckpt-every 2500 \
        --density-components 128 --density-hidden 512 --density-hedge \
        --adaptive-geo-sigma --spread-weight 0.1 --edge-weight 0.1 \
        --coassoc-weight 0.2 --ensemble-glob "$ENSEMBLE_GLOB" \
        --structured-sphere --veg-block-dims 32 --arch-block-dims 48 \
        --veg-block-weight 1.0 --arch-block-weight 1.0 --uncertainty-weight-blocks \
        --source-adv-weight 0.3 --source-adv-lambda-ramp --source-adv-lambda-max 2.0 \
        --residualize-source-targets \
        --stability-head --stability-weight "$STABILITY_WEIGHT" \
        --cov-calib-weight "$COV_CALIB_WEIGHT" --cov-calib-samples 64 \
        || die "train (v2_phase6c_structured)"
fi
notify "stage 5/6 structured retrain done (6c + stability $STABILITY_WEIGHT + cov-calib $COV_CALIB_WEIGHT)"

# ============================================================================
# Stage 6 — deliverables: both recipes, post-hoc sigma-temp, promote/reject
# ============================================================================
say "== stage 6/6: eval deliverables + post-hoc calibration + verdict =="
best_of() { if have "$1/best_val_nll.pt"; then echo "$1/best_val_nll.pt"; else echo "$1/final.pt"; fi; }
B4=$(best_of "$CKPT4"); B6=$(best_of "$CKPT6")
say "  checkpoints: plain=$B4 candidate=$B6"

if ! have "$EVAL/field_deliverables_v2_phase4.json"; then
    wait_gpu "deliverables (plain)"
    run "${PY[@]}" -m bidirectional_model.eval_field_deliverables --ckpt "$B4" \
        --out "$EVAL/field_deliverables_v2_phase4" \
        || die "eval_field_deliverables (v2_phase4_field)"
fi
if ! have "$EVAL/field_deliverables_v2_phase6c.json"; then
    wait_gpu "deliverables (6c)"
    run "${PY[@]}" -m bidirectional_model.eval_field_deliverables --ckpt "$B6" \
        --out "$EVAL/field_deliverables_v2_phase6c" \
        || die "eval_field_deliverables (v2_phase6c_structured)"
fi

# Post-hoc variance-temperature scaler (cov@50/90 before/after) on BOTH
# checkpoints; the fitted temperature is saved with the eval artifacts
# (<out>_calibration.json, key 'variance_temperature').
if ! have "$EVAL/calib_v2_phase4_calibration.json"; then
    run "${PY[@]}" -m bidirectional_model.eval_field --fit-sigma-temp --ckpt "$B4" \
        --out "$EVAL/calib_v2_phase4" \
        || die "post-hoc sigma-temp (v2_phase4_field)"
fi
if ! have "$EVAL/calib_v2_phase6c_calibration.json"; then
    run "${PY[@]}" -m bidirectional_model.eval_field --fit-sigma-temp --ckpt "$B6" \
        --out "$EVAL/calib_v2_phase6c" \
        || die "post-hoc sigma-temp (v2_phase6c_structured)"
fi

# Joint-space §6.3 probe on the candidate (floored, leak-free).
if ! have "$EVAL/field_report_joint_phase6c.json"; then
    run "${PY[@]}" -m bidirectional_model.eval_field --space joint --ckpt "$B6" \
        --split spatial_block --n-ref 200000 --n-query 5000 --k 50 \
        --bandwidth-m 5000 --prior-floor-eps 0.05 \
        --out "$EVAL/field_report_joint_phase6c" \
        || die "joint §6.3 probe (v2_phase6c_structured)"
fi

# Promote/reject verdict (rule pre-stated in V2_RETRAIN_PLAN.md §5).
if [ "$DRY" = 1 ]; then
    say "  would assemble $EVAL/v2_recipe_verdict.md (PROMOTE iff no field regression AND calibration no worse)"
    notify "dry-run complete — resolved plan printed; nothing was run"
    exit 0
fi
SUMMARY=$("${PY[@]}" - <<'EOF'
import json, os
E = "bidirectional_model/eval/v2"
p4 = json.load(open(f"{E}/field_deliverables_v2_phase4.json"))
p6 = json.load(open(f"{E}/field_deliverables_v2_phase6c.json"))
c6 = json.load(open(f"{E}/calib_v2_phase6c_calibration.json"))
g4, g6 = (d["mdn_conditional_minus_prior"]["mean_gain_nats"] for d in (p4, p6))
m4, m6 = (d["mode_localization"]["median_mode_error_km"] for d in (p4, p6))
k4, k6 = (d["hpd_calibration"]["coverage_at_nominal_90"] for d in (p4, p6))
before = c6["report_before"]["coverage_at_nominal_90"]
after = c6["report_after"]["coverage_at_nominal_90"]
s = c6["variance_temperature"]
# final val source_adv_acc for the structured run (low = source stripped)
sa = float("nan")
mp = "bidirectional_model/checkpoints/v2_phase6c_structured/metrics.jsonl"
if os.path.exists(mp):
    vals = [json.loads(l).get("metric/source_adv_acc") for l in open(mp) if '"val"' in l]
    vals = [v for v in vals if v is not None and v == v]
    if vals:
        sa = vals[-1]
# Rule (V2_RETRAIN_PLAN.md §5): PROMOTE 6c iff the field does not regress
# (gain >= plain - 0.05 nats AND mode err <= plain + 1 km) AND calibration is
# no worse (|cov@90 - 0.9| <= plain's). Otherwise REJECT (plain stays of record).
ok_field = (g6 >= g4 - 0.05) and (m6 <= m4 + 1.0)
ok_calib = abs(k6 - 0.9) <= abs(k4 - 0.9) + 1e-9
verdict = "PROMOTE" if (ok_field and ok_calib) else "REJECT"
lines = [
    "# v2 retrain — recipe verdict (plain field recipe vs 6c structured)",
    "",
    "| deliverable | v2_phase4 (plain) | v2_phase6c (6c+stability+cov-calib) |",
    "|---|---|---|",
    f"| MDN gain (nats) | {g4:+.3f} | {g6:+.3f} |",
    f"| median mode error (km) | {m4:.1f} | {m6:.1f} |",
    f"| cov@90 (in-model) | {k4:.3f} | {k6:.3f} |",
    f"| cov@90 post-hoc (6c) | — | {before:.3f} -> {after:.3f} (s={s:.2f}) |",
    f"| final val source_adv_acc | — | {sa:.3f} (chance 0.167, low=stripped) |",
    "",
    f"**Verdict: {verdict}** (rule: no field regression AND calibration no worse; "
    "pre-stated in V2_RETRAIN_PLAN.md §5)",
]
open(f"{E}/v2_recipe_verdict.md", "w").write("\n".join(lines) + "\n")
print(f"{verdict} | gain {g4:+.2f}->{g6:+.2f} | mode {m4:.1f}->{m6:.1f} km | "
      f"cov@90 {k4:.2f}->{k6:.2f} (posthoc {before:.2f}->{after:.2f}, s={s:.2f}) | "
      f"src_adv {sa:.3f}")
EOF
) || die "verdict assembly"
notify "stage 6/6 deliverables complete. $SUMMARY. Verdict: $EVAL/v2_recipe_verdict.md"
notify "LANE COMPLETE — candidate ckpt: $B6 (promote/reject per verdict); plain baseline: $B4"
