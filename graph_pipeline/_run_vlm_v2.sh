#!/bin/bash
#
# V2_MILESTONE support (VERIFY-2 (d)2): this driver inherits V2_MILESTONE from
# the environment (exported by _run_wsf_v2.sh for M2/M3; M1 = unsuffixed). All
# python steps route dirs through graph_pipeline.config + interp_common, which
# are milestone-aware — the driver itself only needs to PRESERVE the variable
# (never unset it) and surface it in logs.
if [ -n "${V2_MILESTONE:-}" ]; then
  case "$V2_MILESTONE" in M1|M2|M3) echo "[driver] V2_MILESTONE=$V2_MILESTONE (milestone-scoped outputs)";; *) echo "FATAL: invalid V2_MILESTONE=$V2_MILESTONE (M1|M2|M3)"; exit 1;; esac
fi
# v2 INTERPRETATION + VLM driver (WP6, 2026-07-16; WSF_READINESS Phase 7 —
# replaces _run_vlm_refresh.sh for the v2 generation, MINUS the forbidden
# identity/name-port stage: **v2 axes are NEW axes** (WSF B25) — v1 axis names,
# pole_terms and ws3d verdicts are NEVER ported forward; check_axis_identity
# refuses to run under *_v2 by construction.
#
# Strict-sequential, artifact-gated (never bare markers), one GPU job at a
# time. Every python stage runs with LANDSCAPE_VARIANT=7b_v2 — the whole
# interpretation family routes through interp_common (anchor dir =
# outputs_v2_7b; v1 dirs are write-refused).
#
# Stages (resume-safe; delete a stage's artifact to redo):
#   [G] Phase-4 GO gate            outputs_v2_7b/gates/PHASE4_GO.ok (operator-
#       written after the D15 decision table reads GO — machine-enforced HALT:
#       interpretation must not start on a FAILed gate battery)
#   [0] compile + selftests        (CPU)
#   [1] make_axis_atlas            (CPU, niced; ~hours; NO identity/name-port)
#   [2] s_axes_extra fit + score-full            (fit CPU; score GPU)
#   [3] s_archetypes fit + assign-full           (GPU; K=48 kept, NO sweep)
#   [4] make_persistence_atlas     (CPU; needs v2 s07e/s14; AIM one-directional
#       tier semantics are built into the script)
#   [5] build_archetype_samples --no-prefilter --all-communities
#   [6] extract_archetype_images   (fresh v2 cache; image_uid identity;
#       crop_version in {0,2})
#   [7] qc metrics + montages  -> ** HUMAN GATE 1 **  fill qc/qc_seed_parts.json
#   [8] qc recalibrate(train) + score-full + annotate + montages --mode model
#       -> ** HUMAN GATE 2 **  touch outputs_v2_7b/qc/QC_APPROVED.ok
#   [9] prefiltered samples rebuild + extract remainder + --finalize
#  [10] caption_archetypes stage A + Σ           (vlm_gemma4; MODELS registry
#       must be re-verified before launch — the VLM field turns over monthly)
#  [11] stage_b extract x3 (7b_v2, aim_v2, vjepa2_v2 incl. the AIM extractor)
#       + regions (CPU) + caption --patch
#  [12] pole_terms                (CPU; generation-stamped, no causal fields)
# ws3d then runs via _run_ws3d_v2.sh (separate unit).
#
# Launch:
#   systemd-run --user --unit=vlm-v2 \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_run_vlm_v2.sh
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
OUT=$PIPE/outputs_v2_7b
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096

PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
NI="ionice -c2 -n6 nice -n10"
THREADS="OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6"
MAIN=$OUT/vlm_v2_driver.log
mkdir -p "$OUT"
# /usr/bin/grep pinned (profile aliases grep to ugrep; empty-input -q/-c differ)
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")

mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1
  return 0; }
die(){ mark "FATAL: $1"; post ":x: vlm-v2 ABORTED at: $1"; exit 1; }
halt(){ mark "HUMAN GATE: $1"; post ":hand: vlm-v2 HALTED at a human gate: $1 — relaunch after the gate."; exit 0; }
step(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $lf"
  "$@" >"$OUT/$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }
gpu_free_wait(){ local w=0 ok=0 napps aout arc
  while true; do
    aout=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null); arc=$?
    if [ $arc -eq 0 ]; then napps=$(printf '%s\n' "$aout" | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c '[^[:space:]]')
    else napps="err"; fi
    if [ "$napps" = "0" ]; then ok=$((ok+1)); [ $ok -ge 2 ] && return 0
    else ok=0; fi
    [ $((w % 600)) -eq 0 ] && mark "  waiting for a free GPU (apps=$napps)"
    sleep 60; w=$((w+60)); done; }

mark "================ VLM v2 DRIVER (PID $$) ================"

# ---- preconditions (artifacts) ----
[ -f "$OUT/V2_ALIGNMENT_ATTESTED.marker" ] || die "V2_ALIGNMENT_ATTESTED.marker missing (B19)"
[ -s "$OUT/embeddings_normed_shape.json" ] || die "outputs_v2_7b s02 shape sidecar missing"
[ -s "$OUT/cross_variant_alignment.parquet" ] || die "v2 rowmap missing (build_cross_variant_rowmap_v2.py)"
export CROSS_VARIANT_ALIGNMENT=$OUT/cross_variant_alignment.parquet
# [G] Phase-4 GO (D15 machine-enforced HALT: no interpretation on a FAILed
# gate battery). The operator writes this file after the decision table.
[ -f "$OUT/gates/PHASE4_GO.ok" ] || halt \
  "outputs_v2_7b/gates/PHASE4_GO.ok absent — score G1-G7 (WP5 score_gates) and, on GO, write the file"

# ---- [0] compile + selftests (CPU) ----
step "compile" vlm00_compile.log env CUDA_VISIBLE_DEVICES="" bash -c "
  $PY_BAUK -m py_compile make_axis_atlas.py s_axes_extra.py s_archetypes.py \
    make_persistence_atlas.py build_archetype_samples.py extract_archetype_images.py \
    qc_archetype_images.py stage_b_patch.py pole_terms.py &&
  $PY_VLM -m py_compile caption_archetypes.py" || die "py_compile"
step "qc_selftest" vlm00_qc_selftest.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  "$PY_BAUK" qc_archetype_images.py selftest || die "qc selftest"

# ---- [1] axis atlas (CPU; v2 axes are NEW — no identity gate, no name port) ----
if [ -s "$OUT/axis_atlas/axis_scores.parquet" ] && [ -s "$OUT/axis_atlas/axis_projectors.npz" ]; then
  mark "[1] axis atlas present — skip"
else
  step "make_axis_atlas" vlm01_atlas.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    "$PY_BAUK" make_axis_atlas.py || die "make_axis_atlas"
  [ -s "$OUT/axis_atlas/axis_scores.parquet" ] || die "atlas gate: axis_scores.parquet missing"
  post ":world_map: v2 axis atlas built (NEW axes — named fresh; no v1 port)."
fi

# ---- [2] model-specific ICA axes (fit CPU, score-full GPU) ----
if [ -s "$OUT/axes_extra/axes_extra_scores_full.npy" ]; then
  mark "[2] axes_extra scored — skip"
else
  [ -s "$OUT/axes_extra/axes_extra.npz" ] || \
    step "s_axes_extra_fit" vlm02_ica_fit.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
      "$PY_BAUK" s_axes_extra.py --device cpu || die "s_axes_extra fit"
  gpu_free_wait
  step "s_axes_extra_scorefull" vlm02_ica_score.log \
    "$PY_BAUK" s_axes_extra.py --device cuda --score-full || die "s_axes_extra score-full"
  [ -s "$OUT/axes_extra/axes_extra_scores_full.npy" ] || die "axes_extra gate"
fi

# ---- [3] archetypes (GPU; K=48 kept — s_archetypes_ksweep is v2-refused) ----
if [ -s "$OUT/archetypes/archetype_mixture_full.npy" ]; then
  mark "[3] archetypes assigned — skip"
else
  gpu_free_wait
  step "s_archetypes" vlm03_aa.log \
    "$PY_BAUK" s_archetypes.py --device cuda --assign-full || die "s_archetypes"
  [ -s "$OUT/archetypes/archetype_mixture_full.npy" ] || die "archetype gate"
fi

# ---- [4] persistence atlas (CPU; tolerated-failure if s07e/s14 not done yet) ----
if [ -s "$OUT/persistence_atlas/atlas.parquet" ]; then
  mark "[4] persistence atlas present — skip"
elif [ -s "$OUT/cluster_signatures_summary.parquet" ]; then
  step "persistence_atlas" vlm04_patlas.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    "$PY_BAUK" make_persistence_atlas.py \
    || mark "[4] WARN persistence atlas failed (inputs incomplete?) — continuing"
else
  mark "[4] SKIP persistence atlas — cluster_signatures_summary.parquet absent (run Phase 2 s14 first)"
fi

# ---- [5] sampler candidates (no prefilter yet — QC model doesn't exist) ----
if [ -s "$OUT/archetype_samples.parquet" ]; then
  mark "[5] samples present — skip"
else
  step "build_samples" vlm05_samples.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    "$PY_BAUK" build_archetype_samples.py --no-prefilter --all-communities \
    || die "build_archetype_samples (--no-prefilter)"
fi

# ---- [6] image extraction (fresh v2 cache; uid-verified) ----
step "extract_images" vlm06_extract.log $NI \
  "$PY_BAUK" extract_archetype_images.py || die "extract_archetype_images"
[ -s "$OUT/archetype_images/coverage.json" ] || die "extraction gate: coverage.json missing"

# ---- [7] QC metrics + montages -> HUMAN GATE 1 (seed pick) ----
step "qc_metrics" vlm07_qc_metrics.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  "$PY_BAUK" qc_archetype_images.py metrics --workers 6 || die "qc metrics"
step "qc_montages" vlm07_qc_montages.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  "$PY_BAUK" qc_archetype_images.py montages --mode metric || true
seed_ok(){ "$PY_BAUK" - <<'PY'
import json, os, sys
p = "outputs_v2_7b/qc/qc_seed_parts.json"
if not os.path.exists(p): sys.exit(1)
c = json.load(open(p))
sys.exit(0 if c.get("pos_parts") and c.get("neg_parts") else 1)
PY
}
seed_ok || { "$PY_BAUK" qc_archetype_images.py recalibrate >"$OUT/vlm07_qc_scaffold.log" 2>&1 || true
  halt "review outputs_v2_7b/qc/montages/ and fill outputs_v2_7b/qc/qc_seed_parts.json (v1 seed constants are INVALID for v2)"; }

# ---- [8] QC train + score + annotate -> HUMAN GATE 2 (QC_APPROVED) ----
[ -s "$OUT/qc/qc_lr_model.npz" ] || step "qc_recalibrate" vlm08_qc_train.log \
  env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  "$PY_BAUK" qc_archetype_images.py recalibrate || die "qc recalibrate/train (precision>=0.98 + guard gates)"
[ -s "$OUT/qc/qc_artifact_scores.npy" ] || step "qc_score_full" vlm08_qc_score.log \
  env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  "$PY_BAUK" qc_archetype_images.py score-full || die "qc score-full"
step "qc_annotate" vlm08_qc_annotate.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  "$PY_BAUK" qc_archetype_images.py annotate || die "qc annotate"
step "qc_montages_model" vlm08_qc_montages.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  "$PY_BAUK" qc_archetype_images.py montages --mode model || true
step "qc_report" vlm08_qc_report.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  "$PY_BAUK" qc_archetype_images.py report || true
[ -f "$OUT/qc/QC_APPROVED.ok" ] || halt \
  "review model montages + qc_artifact_report.md, pin thresholds, then: touch outputs_v2_7b/qc/QC_APPROVED.ok"

# ---- [9] prefiltered rebuild + extract remainder + finalize ----
if [ ! -f "$OUT/.vlm09_finalized" ]; then
  step "build_samples_prefiltered" vlm09_samples.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    "$PY_BAUK" build_archetype_samples.py --all-communities || die "prefiltered samples rebuild"
  step "extract_remainder" vlm09_extract.log $NI \
    "$PY_BAUK" extract_archetype_images.py || die "extract remainder"
  step "qc_metrics_new" vlm09_qc_metrics.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    "$PY_BAUK" qc_archetype_images.py metrics --workers 6 || true
  step "finalize" vlm09_finalize.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    "$PY_BAUK" build_archetype_samples.py --finalize || die "finalize (caption_set/stage_b_set)"
  touch "$OUT/.vlm09_finalized"
fi

# ---- [10] Stage A + Σ captioning (vlm_gemma4; ONE model resident at a time).
# RE-VERIFY the MODELS registry in caption_archetypes.py before this runs —
# the VLM field turns over monthly.
if [ -s "$OUT/vlm_characterization/characterization.json" ]; then
  mark "[10] characterization present — skip"
else
  gpu_free_wait
  step "caption_stageA" vlm10_caption.log \
    "$PY_VLM" caption_archetypes.py --models qwen3.5,gemma4-e4b \
    || die "caption stage A+Σ"
  [ -s "$OUT/vlm_characterization/characterization.json" ] || die "characterization gate"
  post ":speech_balloon: v2 Stage A + Σ complete."
fi

# ---- [11] Stage B: extract x3 -> regions -> region captions ----
for V in 7b_v2 aim_v2 vjepa2_v2; do
  gpu_free_wait
  step "stageb_extract_$V" "vlm11_sb_$V.log" \
    "$PY_BAUK" stage_b_patch.py extract "$V" || die "stage_b extract $V"
done
step "stageb_regions" vlm11_regions.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  "$PY_BAUK" stage_b_patch.py regions || die "stage_b regions"
gpu_free_wait
step "caption_patch" vlm11_caption_patch.log \
  "$PY_VLM" caption_archetypes.py --models qwen3.5,gemma4-e4b --patch --no-synth \
  || die "caption --patch"

# ---- [12] pole_terms (fresh v2; generation-stamped, no causal inheritance) ----
step "pole_terms" vlm12_pole_terms.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  "$PY_BAUK" pole_terms.py run || die "pole_terms"
[ -s "$OUT/vlm_characterization/pole_terms.json" ] || die "pole_terms gate"

date '+%F %T' > "$OUT/VLM_V2_DONE.marker"
mark "================ VLM v2 DRIVER COMPLETE ================"
post ":checkered_flag: vlm-v2 complete — v2 atlas/ICA/archetypes/QC/captions/pole_terms delivered (ws3d next via _run_ws3d_v2.sh)."
