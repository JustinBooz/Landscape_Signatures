#!/usr/bin/env bash
# Statistical-rigor extension lane — v2 GENERATION (WSF_READINESS B18).
# Per v2 backbone: s23 (effective-n; needs s17->s18 done) -> s24 (PERMANOVA,
# v2 factor block) -> s22 --within; then the cross-backbone s22 pairs
# (7b_v2 x aim_v2, 7b_v2 x vjepa2_v2, aim_v2 x vjepa2_v2 — every pair through
# the v2 image_uid rowmap via CROSS_VARIANT_ALIGNMENT, NEVER the v1 map);
# then s21 (equivalence/MDE harvest) last, after s07g/s07k reports exist for
# all three. Pre-registration: config/stats_extension_preregistration.yaml —
# s24 REFUSES to run under *_v2 until its permanova_v2 amendment block exists.
#
# AIM-7B (aim_v2) is a deliberately-weaker ONE-DIRECTIONAL robustness control
# (PREREG_AMENDMENTS #4): every aim_v2 line below is labeled as such; its
# readings falsify, they never confirm. aim_v2 and 7b_v2 share the tag STRING
# native4096 (unrelated spaces) — disambiguate by VARIANT, never by tag.
#
# CPU-ONLY, strictly sequential (one job at a time — the 2026-06-08 F9 lesson:
# no parallel lanes). GATED ON ARTIFACTS in outputs_v2_* (ref Leiden seeds 0+1,
# stl sidecar, s18 global frame, s07g/s07k reports) — NEVER on a BASE_DIR
# marker like FINISH_ALL_DONE.marker, which is generation-unscoped and already
# on disk from v1 (B18). SKIP_GATE=1 bypasses the waits (dev only).
#
# Optional: V2_MILESTONE=M1|M2|M3 is honored (config.py suffixes every
# outputs_v2_* dir; this driver gates + writes inside the suffixed dirs).
#
# Launch:  systemd-run --user --unit=stats-ext-v2 -p ManagedOOMPreference=avoid \
#              bash /home/jubooz/landscape_signatures/graph_pipeline/_run_stats_extension_v2.sh
# Log:     stats_extension_v2.log
# Marker:  <v2 hub>/stats_ext/STATS_EXTENSION_V2_DONE.marker  (generation-scoped;
#          informational only — downstream consumers must gate on artifacts).
set -uo pipefail
cd "$(dirname "$0")"

GREP=/usr/bin/grep    # the interactive profile wraps grep with ugrep — pin GNU grep
LOG=stats_extension_v2.log
# systemd user units don't inherit the conda PATH — call the env python by
# absolute path (no `conda run`, which needs conda on PATH and fails rc=127).
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8

# Milestone suffix (config.py per-milestone OUTPUT_DIR isolation, B3).
SFX=""
if [ -n "${V2_MILESTONE:-}" ]; then SFX="_${V2_MILESTONE}"; fi

# v2 trio: variant -> output dir + raw native tag (dims pinned in config.py).
VARIANTS=(7b_v2 aim_v2 vjepa2_v2)
declare -A DIRS=( [7b_v2]="outputs_v2_7b${SFX}" [aim_v2]="outputs_v2_aim${SFX}" \
                  [vjepa2_v2]="outputs_v2_vjepa2${SFX}" )
declare -A TAGS=( [7b_v2]=native4096 [aim_v2]=native4096 [vjepa2_v2]=native1664 )
declare -A LABEL=( [7b_v2]="" [vjepa2_v2]="" \
                   [aim_v2]=" [ONE-DIRECTIONAL CONTROL]" )

HUB="${DIRS[7b_v2]}"
ALIGNMENT="$(pwd)/${HUB}/cross_variant_alignment.parquet"
MARKER_DIR="${HUB}/stats_ext"
MARKER="${MARKER_DIR}/STATS_EXTENSION_V2_DONE.marker"

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

# wait_for <desc> <path...> — artifact gate: block until every path exists.
wait_for() {
  local desc="$1"; shift
  if [ "${SKIP_GATE:-0}" = "1" ]; then log "gate SKIPPED ($desc)"; return 0; fi
  local missing
  while :; do
    missing=""
    for p in "$@"; do [ -e "$p" ] || missing="$missing $p"; done
    [ -z "$missing" ] && { log "gate passed: $desc"; return 0; }
    log "gate: waiting for $desc — missing:$missing (sleep 300)"
    sleep 300
  done
}

FAILED=0
run_step() {  # run_step <desc> <env-variant> <cmd...>
  local desc="$1" variant="$2"; shift 2
  log "START $desc"
  LANDSCAPE_VARIANT="$variant" REDUCTION_TAG="${TAGS[$variant]}" \
    CROSS_VARIANT_ALIGNMENT="$ALIGNMENT" \
    nice -n 10 "$PY" "$@" >> "$LOG" 2>&1
  local rc=$?
  log "END   $desc rc=$rc"
  if [ $rc -ne 0 ]; then FAILED=1; fi
  return 0   # sequential-but-resilient; rc recorded, marker withheld on failure
}

log "=== stats-extension-v2 lane starting (pid $$; milestone='${V2_MILESTONE:-none}') ==="

# ---- per-backbone lane: s23 -> s24 -> s22 --within --------------------------
for V in "${VARIANTS[@]}"; do
  D="${DIRS[$V]}"; T="${TAGS[$V]}"
  REF0="${D}/leiden_${T}_k100_snn_jaccard_res100_seed0.npy"
  REF1="${D}/leiden_${T}_k100_snn_jaccard_res100_seed1.npy"   # s22 seed ceiling
  wait_for "[$V] within prerequisites" \
    "${D}/manifest.parquet" \
    "${D}/embeddings_normed_shape.json" \
    "$REF0" "$REF1" \
    "${D}/stl_point_validation.parquet" \
    "${D}/ws1_global_frame_${T}.npz"
  run_step "s23 neff_audit [$V/${T}]${LABEL[$V]}" "$V" s23_neff_audit.py
  run_step "s24 permanova  [$V/${T}]${LABEL[$V]}" "$V" s24_permanova.py
  run_step "s22 within     [$V/${T}]${LABEL[$V]}" "$V" s22_bootstrap_ci.py --within
done

# ---- cross-backbone s22 pairs (v2 rowmap ONLY; F8/B15 rule) ------------------
wait_for "v2 cross-variant rowmap" "$ALIGNMENT"
run_step "s22 pair 7b_v2 x aim_v2 [ONE-DIRECTIONAL CONTROL pair]" \
  7b_v2 s22_bootstrap_ci.py --pair 7b_v2 aim_v2
run_step "s22 pair 7b_v2 x vjepa2_v2 [headline cross-paradigm pair]" \
  7b_v2 s22_bootstrap_ci.py --pair 7b_v2 vjepa2_v2
run_step "s22 pair aim_v2 x vjepa2_v2 [ONE-DIRECTIONAL CONTROL pair]" \
  7b_v2 s22_bootstrap_ci.py --pair aim_v2 vjepa2_v2

# ---- s21 last: needs s07g + s07k reports for all three ----------------------
S21_GATES=()
for V in "${VARIANTS[@]}"; do
  D="${DIRS[$V]}"; T="${TAGS[$V]}"
  S21_GATES+=( "${D}/clusterability_report.json" "${D}/tooling_sensitivity_${T}.json" )
done
wait_for "s21 prerequisites (s07g/s07k reports, all three backbones)" "${S21_GATES[@]}"
# s21 itself prefers clusterability_report*dedup*.json (D5) when present.
run_step "s21 equivalence/MDE [v2 trio; AIM one-directional]" 7b_v2 s21_equivalence_mde.py

mkdir -p "$MARKER_DIR"
if [ $FAILED -eq 0 ]; then
  date > "$MARKER"
  log "=== stats-extension-v2 lane COMPLETE (marker written: $MARKER) ==="
else
  date > "${MARKER}.FAILED"
  log "=== stats-extension-v2 lane FINISHED WITH FAILURES (see log; no clean marker) ==="
  exit 1
fi
