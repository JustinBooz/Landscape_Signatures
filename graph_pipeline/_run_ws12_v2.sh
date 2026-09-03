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
# WS1 + WS2 v2 launcher (WP6, 2026-07-16; WSF_READINESS B19 — replaces
# _run_ws12_after_vjepa.sh for the v2 generation). Runs the Tier-1 probes
# strictly sequentially per v2 backbone:
#   WS2a s15 localizability  ->  WS2b s16 gradient/edges  ->
#   WS1  s17 units -> s18 global frame -> s19 geometry/nesting (GPU-ONLY) ->
#   s20 STL concordance
# GATES ARE ARTIFACTS, NEVER STANDALONE MARKERS (F9 lesson): per variant we
# require the s04 kNN + the V2_ALIGNMENT_ATTESTED.marker (B19 attestation,
# written by build_corrected_manifest.py --write-marker) + geodata_enriched
# (s17 hard-fails without it under *_v2) before starting; each step is gated
# on its own output artifact afterwards. The v1 markers/dirs are NEVER read.
#
# EXIT CODES (adversarial-review fix 2026-07-31 — skips are LOUD, never
# silent success): 0 = every variant ran to its terminal artifact; 3 = at
# least one variant was SKIPPED on a missing precondition (kNN / attestation
# / geodata sidecar) — the run is INCOMPLETE and the orchestrator
# (_run_wsf_v2.sh) treats rc=3 as failure; 1 = a step failed or an expected
# artifact is missing.
#
# Variant order matters: later variants' s15/s16 reports pick up the earlier
# variants' grids for the opportunistic cross-backbone Spearman. aim_v2 is the
# ONE-DIRECTIONAL control (D17) — its WS1/WS2 fields are computed like the
# others but read falsifier-only downstream.
#
# Launch (long-runner — systemd-run per project rule):
#   systemd-run --user --unit=ws12-v2 \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_run_ws12_v2.sh
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
# s19 is GPU-ONLY (project rule; raises on CPU). It is the ONLY GPU job here.
export S19_DEVICE=cuda
# CPU lanes thread-capped (concurrent-lane oversubscription lesson)
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6

# ABSOLUTE conda python — never `conda run` inside systemd units.
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
NI="ionice -c2 -n6 nice -n10"
MAIN=ws12_v2.log
# /usr/bin/grep pinned: the interactive profile aliases grep to ugrep, whose
# -q/-c exit semantics differ on empty input.
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")

mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1
  return 0; }
run(){ local n="$1" lf="$2"; shift 2; mark "START $n -> $lf"
  $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $n rc=$rc"; return $rc; }
# artifact gate: fail the variant loudly if a step's output is absent after it ran
need(){ [ -s "$1" ] || { mark "FATAL: expected artifact missing: $1"
  post ":x: ws12-v2 ABORTED — expected artifact missing: $1"; exit 1; }; }

mark "================= WS1+WS2 v2 LAUNCHER (PID $$) ================="
post ":rocket: WS1+WS2 v2 Tier-1 probes starting (7b_v2 -> aim_v2 -> vjepa2_v2; artifact-gated; s19 GPU-only)."

# LOUD-SKIP accounting (adversarial-review fix): a skipped variant is an
# INCOMPLETE run, never a silent success — every skip is recorded here and
# the driver exits 3 if any variant was skipped (see EXIT CODES above).
SKIPPED=""
skip_variant(){ # $1=variant $2=reason
  SKIPPED="$SKIPPED $1"
  mark "SKIP (RUN INCOMPLETE) $1 — $2"
  post ":warning: ws12-v2 SKIPPED $1 (run will exit 3 = incomplete): $2"
}

# v2 trio (aim_v2 shares the native4096 TAG STRING with 7b_v2 — disambiguated
# everywhere by VARIANT/OUTPUT_DIR, never by tag)
for cfg in "7b_v2:native4096:outputs_v2_7b" \
           "aim_v2:native4096:outputs_v2_aim" \
           "vjepa2_v2:native1664:outputs_v2_vjepa2"; do
  IFS=: read -r VAR TAG OUT <<< "$cfg"
  export LANDSCAPE_VARIANT=$VAR REDUCTION_TAG=$TAG
  # ---- per-variant preconditions (artifacts) ----
  if [ ! -s "$OUT/neighbors_k100_${TAG}.npy" ]; then
    skip_variant "$VAR" "no canonical kNN ($OUT/neighbors_k100_${TAG}.npy)"; continue
  fi
  if [ ! -f "$OUT/V2_ALIGNMENT_ATTESTED.marker" ]; then
    skip_variant "$VAR" "V2_ALIGNMENT_ATTESTED.marker missing (B19 attestation; run build_corrected_manifest.py --write-marker)"; continue
  fi
  if [ ! -s "$OUT/geodata_enriched.parquet" ]; then
    skip_variant "$VAR" "geodata_enriched.parquet missing (s17 hard-fails under *_v2; enrich first)"; continue
  fi
  mark "########## $VAR / $TAG ##########"

  run "s15_$VAR" "ws12v2_s15_$VAR.log" "$PY" s15_localizability.py \
    || { post ":x: ws12-v2 $VAR s15 FAILED (ws12v2_s15_$VAR.log)"; exit 1; }
  need "$OUT/localizability_per_image.parquet"

  run "s16_$VAR" "ws12v2_s16_$VAR.log" "$PY" s16_gradient_field.py \
    || { post ":x: ws12-v2 $VAR s16 FAILED (ws12v2_s16_$VAR.log)"; exit 1; }
  need "$OUT/gradient_field_grid.parquet"

  run "s17_$VAR" "ws12v2_s17_$VAR.log" "$PY" s17_admin_units.py \
    || { post ":x: ws12-v2 $VAR s17 FAILED (ws12v2_s17_$VAR.log)"; exit 1; }
  need "$OUT/ws1_units.parquet"

  run "s18_$VAR" "ws12v2_s18_$VAR.log" "$PY" s18_global_frame.py \
    || { post ":x: ws12-v2 $VAR s18 FAILED (ws12v2_s18_$VAR.log)"; exit 1; }
  need "$OUT/ws1_global_frame_${TAG}.npz"

  # s19 — GPU-ONLY (S19_DEVICE=cuda exported above; the step RAISES on CPU).
  # NOTE prereg threshold decision (recalibrate v1-calibrated n_floor_min /
  # curvature_gap_min vs dated retain-amendment) must be LOGGED before the
  # first real v2 s19 — see v2/PREREG_AMENDMENTS_DRAFTS.md.
  run "s19_$VAR" "ws12v2_s19_$VAR.log" "$PY" s19_unit_geometry.py \
    || { post ":x: ws12-v2 $VAR s19 FAILED (ws12v2_s19_$VAR.log)"; exit 1; }
  need "$OUT/ws1_unit_geometry.parquet"

  run "s20_$VAR" "ws12v2_s20_$VAR.log" "$PY" s20_stl_concordance.py \
    || { post ":x: ws12-v2 $VAR s20 FAILED (ws12v2_s20_$VAR.log)"; exit 1; }
  # s20 skips gracefully when stl_point_validation is absent — warn, don't die
  [ -s "$OUT/stl_concordance_report.json" ] \
    || mark "WARN $VAR — s20 produced no report (stl_point_validation missing? run s12 first)"

  # variant-scoped completion record (informational; artifacts above decide)
  date '+%F %T' > "$OUT/WS12_V2_DONE.marker"
  mark "$VAR complete — WS12_V2_DONE.marker written in $OUT"
  post ":white_check_mark: ws12-v2 $VAR complete (s15..s20; artifacts verified)."
done

if [ -n "$SKIPPED" ]; then
  mark "================= WS1+WS2 v2 LAUNCHER INCOMPLETE ================="
  mark "SKIPPED VARIANT(S):$SKIPPED — preconditions missing (see SKIP lines above)."
  mark "Exiting 3 so the orchestrator NEVER records this run as complete."
  post ":x: ws12-v2 INCOMPLETE — skipped:$SKIPPED (exit 3; fix the missing preconditions and re-run)."
  exit 3
fi
mark "================= WS1+WS2 v2 LAUNCHER COMPLETE ================="
post ":checkered_flag: ws12-v2 finished for ALL v2 backbones (no variant skipped)."
