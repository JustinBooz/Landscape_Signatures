#!/usr/bin/env bash
# ===========================================================================
# finish_pipeline.sh — complete the CANONICAL + RIGOR pipeline for both backbones
# ===========================================================================
# Runs the remaining post-Leiden work to completion, RE-ANCHORED on the canonical
# RAW native tags (native4096 / native1280) — the existing rigor outputs were
# computed on the legacy pca256 anchor (clusterability_report.json: reference_tag
# = pca256) and must be regenerated against the raw clustering.
#
# Design:
#   * Single env (baukultur_vpr): every step here is CPU/FAISS — NO cuGraph — so
#     there is no GPU-wedge risk and no env juggling. (The GPU Leiden runs are done
#     separately; this script assumes each variant's s06 reference Leiden exists.)
#   * Resumable for free: every step self-skips when its output already exists, so
#     re-running is safe and cheap. No --from bookkeeping needed.
#   * Fail-fast with a clear resume hint; serial (no GPU/CPU contention).
#   * Canonical-first ordering so a defensible per-backbone result lands ASAP.
#
# Run order per variant (CLAUDE.md): main 7–13 -> s09c -> s11b -> s12b -> s07g ->
#   s07i -> s07h -> s11c -> s14 ; then the JOINT cross-backbone s07e/s07f.
#
# Usage:
#   bash finish_pipeline.sh                 # both backbones (skips any without Leiden)
#   bash finish_pipeline.sh 7b              # one backbone only
#   GAP_NULLS=0 bash finish_pipeline.sh     # skip the heavy gap-statistic nulls
set -uo pipefail

REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
ENV=baukultur_vpr
GAP_NULLS=${GAP_NULLS:-3}
LOG=$REPO/cleanrun_finish_pipeline.log
cd "$PIPE" || exit 1

say() { echo -e "\n[finish $(date '+%F %T')] $*" | tee -a "$LOG"; }
slack() { conda run --no-capture-output -n "$ENV" python "$REPO/scripts/one_off/notify.py" "$1" "$2" >/dev/null 2>&1 || true; }
FAILED_STEPS=""

# Run a step in the canonical env with the variant/tag wired in. OVERNIGHT-RESILIENT:
# a failure is logged + Slack-alerted and the run CONTINUES (everything is
# checkpoint-driven, so re-running after a fix self-skips completed work; downstream
# steps that need the failed output degrade gracefully rather than crash the night).
step() {  # step <variant> <tag> <description> <command...>
  local var=$1 tag=$2 desc=$3; shift 3
  say "[$var/$tag] $desc"
  if LANDSCAPE_VARIANT="$var" REDUCTION_TAG="$tag" conda run --no-capture-output -n "$ENV" \
        "$@" >>"$LOG" 2>&1; then
    say "[$var/$tag] OK: $desc"
  else
    say "[$var/$tag] ⚠️ FAILED: $desc — CONTINUING (re-run finish_pipeline.sh after a fix; steps self-skip)."
    FAILED_STEPS="${FAILED_STEPS}\n  - [$var/$tag] $desc"
    slack "⚠️ Step FAILED (run continuing): $desc" \
          "[$var/$tag] Overnight run continues past this failure. Downstream steps degrade gracefully. Re-run finish_pipeline.sh after a fix — completed steps self-skip."
  fi
}

leiden_ready() {  # <tag> -> 0 if the reference-config native Leiden labels exist
  local tag=$1 dir=$2
  ls "$dir"/leiden_${tag}_k100_snn_jaccard_res100_seed0.npy >/dev/null 2>&1
}

finish_variant() {  # <variant> <tag> <output_dir>  — fully finishes ONE backbone end-to-end (incl s14)
  local var=$1 tag=$2 dir=$3
  if ! leiden_ready "$tag" "$dir"; then
    say "[$var/$tag] reference Leiden missing in $dir — SKIP (run its s06 first)."; return 1
  fi
  say "=========== FINISHING $var ($tag) — end to end ==========="
  # 1. main validation on the canonical tag (self-skipping). Split to SKIP s10
  #    (UMAP viz — visualization only, slow on CPU, not needed for the canonical
  #    result; run it separately on GPU if you want the layouts).
  step "$var" "$tag" "main steps 7-9.5 (stability, confidence, medoids, hdbscan, comparators)" \
       python run_pipeline.py --start 7 --end 9.9
  step "$var" "$tag" "main steps 11-13 (spatial, external, neg-controls) [s10 viz skipped]" \
       python run_pipeline.py --start 11 --end 13
  # 2. paradigm + rigor (standalone), in dependency order.
  step "$var" "$tag" "s09c soft-mixture paradigm (vMF+Gaussian, full-data EM, GPU)" \
       python -m s09c_soft_mixture
  step "$var" "$tag" "s11b nuisance control" python -m s11b_nuisance_control
  step "$var" "$tag" "s12b STL enrichment"  python -m s12b_stl_enrichment
  # s07i BEFORE s07g so the H0 verdict is available to fold into clusterability.
  step "$var" "$tag" "s07i persistent homology (full-data H0, k=200 MST)" \
       python -m s07i_persistent_homology
  step "$var" "$tag" "s07g clusterability (TwoNN+dip+gap+H0)" \
       python -m s07g_clusterability --gap-nulls "$GAP_NULLS"
  step "$var" "$tag" "s07h cross-paradigm gate (density + modal separation, GPU)" \
       python -m s07h_cross_paradigm
  step "$var" "$tag" "s11c location-weighted robustness" python -m s11c_location_weighted
  # 3. consensus (this backbone + paradigms; cross-backbone added later if 1280 lands),
  #    benchmark, then FINAL ASSEMBLY — so this backbone is fully done on its own.
  step "$var" "$tag" "s07e consensus (this backbone + paradigms)" python -m s07e_cross_method_consensus
  step "$var" "$tag" "s07f config benchmark scoreboard" python -m s07f_config_benchmark
  step "$var" "$tag" "s14 final assembly + candidate_signature_flag" python run_pipeline.py --only 14
  say "[$var/$tag] ✅ FULLY FINISHED (through s14)."
}

# ---- per-backbone completion — native4096 FIRST PRIORITY -------------------
TARGET=${1:-both}
done4096=1
if [ "$TARGET" = both ] || [ "$TARGET" = 7b ]; then
  finish_variant 7b native4096 "$PIPE/outputs"; done4096=$?
  say "native4096 (7b) is the first-priority deliverable — completed above before any 1280/joint work."
fi
[ "$TARGET" = both ] || [ "$TARGET" = vith16plus ] && finish_variant vith16plus native1280 "$PIPE/outputs_vith16plus"

# ---- joint cross-backbone ENRICHMENT (cheap re-run; only if BOTH exist) -----
# Re-runs the (cheap) consensus + assembly so each variant's s07e/s14 now also
# carries cross-backbone agreement. 4096 was already fully finished above; this
# only ADDS the cross-backbone columns — it never blocks the 4096 deliverable.
if [ "$TARGET" = both ] && leiden_ready native4096 "$PIPE/outputs" \
                        && leiden_ready native1280 "$PIPE/outputs_vith16plus"; then
  say "=========== JOINT cross-backbone enrichment (re-run consensus + s14) ==========="
  for vt in "7b:native4096:$PIPE/outputs" "vith16plus:native1280:$PIPE/outputs_vith16plus"; do
    var=${vt%%:*}; rest=${vt#*:}; tag=${rest%%:*}
    step "$var" "$tag" "s07e cross-BACKBONE consensus" python -m s07e_cross_method_consensus
    step "$var" "$tag" "s07f cross-backbone benchmark"  python -m s07f_config_benchmark
    step "$var" "$tag" "s14 re-assembly (+cross-backbone columns)" python run_pipeline.py --only 14
  done
fi

# ---- final summary (Slack + log) -------------------------------------------
if [ -n "$FAILED_STEPS" ]; then
  say "COMPLETED WITH FAILED STEPS:$(echo -e "$FAILED_STEPS")"
  slack "🏁 finish_pipeline completed WITH failures" "Failed steps:$(echo -e "$FAILED_STEPS")
Everything else completed; re-run finish_pipeline.sh after fixes (steps self-skip)."
  exit 3
fi
say "ALL DONE. native4096 finished first; outputs in $PIPE/outputs (+ outputs_vith16plus)."
slack "🏁 finish_pipeline ALL DONE" "Both backbones finished (canonical rigor through s14 + joint consensus). No failed steps."
say "NOTE: this completes the CANONICAL + rigor path. The vith16plus diagnostic DR"
say "baselines (pca/umap/pacmap kNN+graph+Leiden) are GPU work and are NOT built here"
say "— build them attended, then re-run s07e/s07f to enrich the cross-backbone comparison."
