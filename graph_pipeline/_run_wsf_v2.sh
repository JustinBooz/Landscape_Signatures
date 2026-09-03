#!/bin/bash
# =============================================================================
# _run_wsf_v2.sh — WS-F v2 CAMPAIGN ORCHESTRATOR (WP7; WSF_READINESS §4 + M7 + B12)
# =============================================================================
# THE one strict-sequential launch driver that takes the v2 dataset from
# landed tars to the full analysis. Human runbook: v2/WSF_RUNBOOK.md.
#
# LAUNCH (long-runner rule — the driver itself is what systemd-run invokes;
# foreground/nohup/& launches get killed, exit 144):
#   systemd-run --user --unit=wsf-v2 \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_run_wsf_v2.sh [flags]
#
# PHASES (each artifact-gated on the REAL outputs — test -s / glob, never markers;
# idempotent: a re-run skips every step whose artifact already exists).
# RESEQUENCED GEOMETRY-FIRST 2026-07-31 per v2/LAUNCH_PLAN.md Phase G/L/C (the
# reframe's priority order): geometry/topology measurements run BEFORE the
# clustering chain; clustering is confirmation, not discovery.
#   0  substrate: preflight + v1 write-protect + battery-cert check ->
#      v2_reconcile -> build_corrected_manifest --write-marker (x3 variants) ->
#      int32 edge-ceiling preflight (check_edge_ceilings.py vs the frozen N,
#      k=50, all three kNN-graph walkers; FAIL -> die) ->
#      build_cross_variant_rowmap_v2 -> phash pass + consolidate ->
#      content-gate parquet REQUIRED -> dedup selector
#   1  per-variant substrate (7b_v2 -> aim_v2 -> vjepa2_v2): run_pipeline
#      --start 2 --end 4 (s02 normalize, s03 pca256 baseline, s04 GPU FAISS
#      kNN k in {50,100,200}; NEVER --start 1). 7b on the 5090, partners on
#      the 4090 (UUID-pinned; single-GPU box falls back sequential-on-one).
#   2  GEOMETRY (LAUNCH_PLAN Phase G) — per variant: s07i H0 (k=50) ->
#      s09 HDBSCAN density paradigm (HDBSCAN_KNN_K=50; the s07h precursor;
#      contingency-vs-Leiden self-skips pre-Leiden, backfilled in phase 3) ->
#      s07j -> s07m -> s07n geodesics `all` (k=50, cert-marker-gated) ->
#      [7b_v2: G6 population battery (subset-injection; self-contained subset
#      s05/s06)]; then cross-model s07n concord (7b<->vjepa2 headline;
#      within-model ceiling data-gated; AIM = WSF_S07N_AIM=1 opt-in) ->
#      WS1/WS2 s15-s20 (sub-driver _run_ws12_v2.sh; s19 GPU-only) ->
#      axes (make_axis_atlas v2 refit) + axes_extra + archetypes ->
#      G4-END CHECKPOINT: axes_nuisance_screen.py (pre-VLM artifact screen;
#      ALARM blocks phase-6 VLM spend, NOT geometry).
#   3  CLUSTERING-AS-CONFIRMATION (LAUNCH_PLAN Phase C) — per variant:
#      s05 graphs (types snn_jaccard/mutual/mutual_snn_jaccard at k=100 —
#      `symmetric` DROPPED; k=50 + k=200 snn_jaccard, the k=200 build under a
#      105 GB quiet-box floor), run_pipeline --only 6 in **rapids_umap** (GPU
#      cuGraph Leiden, LEIDEN_MAX_PARALLEL=1; routing UNCHANGED), s09
#      contingency backfill, run_pipeline --start 7 --end 8 (s07/s07b/s08;
#      s09b FINCH REMOVED from the run set — user drop 2026-07-31), graph
#      .npz reclaim, run_pipeline --start 11 --end 13 (s14 runs ONCE, as the
#      terminal --require-gates assembly AFTER its gate inputs exist), then
#      the rigor finish
#      in registered order (s09c -> s11b -> s12b -> [s07i from phase 2] ->
#      s07g --g6 -> s07h -> s07e -> s07f -> s11c -> s14 --require-gates ->
#      s07k -> s20 STL backfill); s07l pairs + interrogation Tier-1 after the
#      loop; then the M1 GATE CHECKPOINT (D15; semantics = REGRESSION STOP
#      only, ANALYSIS_REFRAME §2): transfer_axes fit+apply -> o2b ->
#      score_gates validate-v1 + score -> o3b + o3b_paired_arms arm1 (G7) ->
#      decision_table. THE DRIVER THEN STOPS. It continues past this point
#      ONLY with an explicit --ack-gates M1 on the SAME invocation; a
#      G1/G4/G5 FAIL writes gates/WSF_HALT.json which machine-blocks phase 6
#      regardless of any flag (only a decision_table re-run that no longer
#      halts lifts it). On ack + no-halt the driver writes gates/PHASE4_GO.ok
#      (consumed by _run_vlm_v2.sh).
#   4  WS1/WS2 Tier-1 probes verify (sub-driver _run_ws12_v2.sh — normally
#      already satisfied by phase 2; idempotent re-invoke + artifact checks)
#   5  stats extension v2     (sub-driver _run_stats_extension_v2.sh)
#   6  interpretation + VLM + ws3d — gated on --ack-vlm AND PHASE4_GO.ok AND
#      no WSF_HALT.json AND the phase-2 axes_nuisance_screen verdict != ALARM
#      (the pre-VLM checkpoint: capture-dominated axes block VLM spend) AND
#      the Leg-C certification marker (warn-only surface; legc_vocab_probes
#      hard-refuses in-code without it) (sub-drivers _run_vlm_v2.sh,
#      _run_ws3d_v2.sh; the VLM driver stops itself at its two HUMAN gates —
#      re-launch after each).
#      Optional Tier-2/3 interrogation tail (v2-trained vocabulary; default OFF):
#      WSF_RUN_TIER2=1 -> sae fit -> ivica fit -> topology summary (7b_v2 anchor);
#      WSF_RUN_TEXTBRIDGE=1 -> textbridge fit (gated on the v2 caption cache).
#      Optional Tier-3 grounding block (human-perception proxies; default OFF):
#      WSF_RUN_GROUNDING=1 -> labes_perception (sidecars only, no external data)
#      -> inventories + photo_density + transfer_probes, each additionally
#      artifact-gated on its fetched-data manifest (skip+warn when absent).
#   7  final: G6 verdict harvest from the phase-3 deduped reports -> gate
#      re-score -> final decision_table (--g6-verdict, --g7-report) ->
#      readiness report.
#
# FLAGS
#   --dry-run              print the full resolved plan + prerequisite status;
#                          runs NOTHING heavy (a few cheap config imports only)
#   --phase N              run only phase N (0..7)
#   --milestone M1|M2|M3   M-ladder position (default M1). M1 uses the plain
#                          outputs_v2_* dirs; M2/M3 export V2_MILESTONE so
#                          config.py suffixes every dir (B3 isolation — the
#                          fov72 same-N swap has NO other failure mode)
#   --ack-gates M1|M2|M3   explicit operator acknowledgement of the phase-3
#                          gate-checkpoint decision table for that milestone
#                          (D15; regression-stop semantics, ANALYSIS_REFRAME §2)
#   --ack-vlm              explicit operator go for phase 6 (VLM/ws3d)
#   --amendments-attested  operator attestation for the final decision table
#                          (PREREG_AMENDMENTS.md has no post-outcome change)
#   --clean-milestone-dir DIR --yes
#                          apply the §4 Phase-M stale-artifact deletion list to
#                          DIR (fallback/reclaim utility; milestone dirs make
#                          this unnecessary for correctness)
#
# ENV KNOBS (all optional)
#   WSF_TAR_DIRS        colon-separated corrected-crop tar dirs (default: the
#                       four M1 source dirs under v2_data/corrected_crops;
#                       M3 adds expansion_crops/mapillary_expansion).
#                       REQUIRED explicitly at M2 (fov72 crop set).
#   WSF_G6_VARIANTS     variants for the G6 population battery (default 7b_v2)
#   WSF_DELETE_GRAPHS   1 (default) = delete consumed graph .npz per variant
#   WSF_MIN_FREE_GB     quiet-box RAM floor before s05/graph phases (default 90;
#                       the k=200 snn_jaccard build overrides to 105 per
#                       s05_ram_projection.md §4 — bound 105.6 GB at 21.5M)
#   WSF_S07N_AIM        1 = also run the AIM geodesic-concordance falsifier pair
#                       (audit §4.6: falsifier-only, DEFERred by default —
#                       CPU-day budget)
#   WSF_SKIP_S09B       (=1, recorded constant) FINCH s09b is OUT of the v2 run
#                       set — user drop 2026-07-31 (PIPELINE_AUDIT §3: no
#                       Q1-Q4/gate/prereg consumer; hierarchy verdict carried
#                       by s07i H0 + s09 leaf on the same MST substrate)
#   WSF_ALLOW_BUSY      1 = don't die on the quiet-box check (warn only)
#   WSF_SKIP_BATTERY_CHECK  1 = skip the M10 battery-certification gate (DEV ONLY)
#   WSF_PHASH_WORKERS   phash streaming workers (default 8)
#   WSF_RUN_TIER2       1 = phase-6 Tier-2/3 interrogation tail (sae -> ivica ->
#                       topology; TRAIN-ON-V2-gated modules, default 0)
#   WSF_RUN_TEXTBRIDGE  1 = phase-6 textbridge fit (needs the v2 caption cache
#                       image_captions_*.json — skipped with a warning if absent)
#   WSF_RUN_GROUNDING   1 = phase-6 Tier-3 grounding block (interim human-
#                       perception proxies validating that the embedding space
#                       measures human landscape perception; default 0):
#                       labes_perception runs from the survey sidecars alone;
#                       inventories (BLN/ISOS designation), photo_density
#                       (revealed behavior) and transfer_probes (ScenicOrNot/
#                       PlacePulse aesthetics transfer) each require their
#                       fetched-data manifest v2_data/grounding/<proxy>/
#                       fetch_manifest.json and are skipped with a warning when
#                       it is absent (acquisition/embedding lanes are written
#                       but DATA-GATED — never auto-run from here)
#
# CONVENTIONS (project rules baked in): absolute conda paths for every
# driver-issued command (systemd units don't inherit the conda PATH), PLUS
# condabin exported onto PATH — the s07i/s09 GPU-MST modules shell out to
# `conda run -n rapids_umap` (s07i_persistent_homology.py:110,
# s09_hdbscan_aux.py:151) and would FileNotFoundError under the systemd
# user manager's PATH otherwise; /usr/bin/grep pinned (the
# interactive profile wraps grep with ugrep — different empty-input -q/-c exit
# semantics); ONE GPU JOB PER DEVICE (F9 lesson — the two-GPU policy pins
# 5090 = 7b lanes + heavy geometry, 4090 = partner lanes, by UUID via
# nvidia-smi, the finalize-driver idiom; index order is not boot-stable; on a
# single-GPU box every lane falls back to the one device, strictly
# sequential); OMP/BLAS capped on CPU lanes (exported below, inherited by
# every step + sub-driver); aim_v2 shares the tag STRING native4096 with
# 7b_v2 — variants are disambiguated by OUTPUT_DIR, NEVER by tag; the v1
# rowmap outputs/cross_variant_alignment.parquet is FORBIDDEN on v2 rows;
# registered v1 artifacts are chmod a-w protected before phase 1.
# =============================================================================
set -euo pipefail

REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
V2DATA=$REPO/v2_data
GREP=/usr/bin/grep
PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_RAPIDS=/home/jubooz/anaconda3/envs/rapids_umap/bin/python
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
# conda front-end for the IN-MODULE GPU-MST spawns (those modules are not
# editable from here): s07i_persistent_homology.py:110 and
# s09_hdbscan_aux.py:151 run ["conda","run","-n","rapids_umap","python",
# "s09_gpu_mst.py",...] and resolve `conda` via PATH. The systemd user
# manager's PATH has NO condabin (verified: systemctl --user
# show-environment), so the documented systemd-run launch would die with an
# unguarded FileNotFoundError at the first phase-2 step (p2.<v>.s07i) —
# spawn failure is not rc!=0, so even s09's CPU-fallback branch is never
# reached. Exported here -> inherited by every step, env-wrapped python
# module and sub-driver. Driver-issued commands still use the absolute env
# pythons above.
CONDABIN=/home/jubooz/anaconda3/condabin
case ":$PATH:" in *":$CONDABIN:"*) : ;; *) export PATH="$CONDABIN:$PATH" ;; esac
NI="ionice -c2 -n6 nice -n10"
LOGDIR=$PIPE/wsf_v2_logs
MAIN=$LOGDIR/wsf_v2.log

export PYTHONUNBUFFERED=1
# CPU-lane thread caps (concurrent-lane oversubscription lesson)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-6}

cd "$PIPE"
mkdir -p "$LOGDIR"

# ---------------------------------------------------------------------------
# flags
# ---------------------------------------------------------------------------
DRY=0; ONLY_PHASE=""; MS=M1; ACK_GATES=""; ACK_VLM=0; AMEND_ATTEST=0
CLEAN_DIR=""; CLEAN_YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --phase) ONLY_PHASE="$2"; shift ;;
    --milestone) MS="$2"; shift ;;
    --ack-gates) ACK_GATES="$2"; shift ;;
    --ack-vlm) ACK_VLM=1 ;;
    --amendments-attested) AMEND_ATTEST=1 ;;
    --clean-milestone-dir) CLEAN_DIR="$2"; shift ;;
    --yes) CLEAN_YES=1 ;;
    --help|-h) sed -n '2,154p' "$0" | $GREP -E '^#' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown flag: $1 (see --help)"; exit 1 ;;
  esac
  shift
done
case "$MS" in M1|M2|M3) : ;; *) echo "--milestone must be M1|M2|M3"; exit 1 ;; esac

# Milestone -> dir suffix (B3). M1 = the plain dirs (matches every WP1-WP6
# default and the on-disk gates/ state); M2/M3 export V2_MILESTONE so
# config.py structurally isolates every output dir.
SFX=""
if [ "$MS" != "M1" ]; then export V2_MILESTONE="$MS"; SFX="_$MS"; else unset V2_MILESTONE || true; fi

VARIANTS=(7b_v2 aim_v2 vjepa2_v2)
declare -A TAG=( [7b_v2]=native4096 [aim_v2]=native4096 [vjepa2_v2]=native1664 )
declare -A DIM=( [7b_v2]=4096 [aim_v2]=4096 [vjepa2_v2]=1664 )
declare -A O=( [7b_v2]=$PIPE/outputs_v2_7b$SFX [aim_v2]=$PIPE/outputs_v2_aim$SFX \
               [vjepa2_v2]=$PIPE/outputs_v2_vjepa2$SFX )
declare -A LBL=( [7b_v2]="" [aim_v2]=" [AIM: ONE-DIRECTIONAL CONTROL]" [vjepa2_v2]="" )
HUB=${O[7b_v2]}
GATES=$HUB/gates
ALIGN=$HUB/cross_variant_alignment.parquet
DEDUP=$HUB/dedup
PHASH_SIDECAR=$DEDUP/phash/phash_sidecar.parquet
HOLDOUT=$PIPE/outputs/crop_audit/confirmatory_holdout_r6.json
CROP_AUDIT=$PIPE/outputs/crop_audit
SYNTH_ROOT=$PIPE/outputs_synthetic
V1_ROWMAP=$PIPE/outputs/cross_variant_alignment.parquet   # FORBIDDEN on v2 rows
GROUND_DATA=$V2DATA/grounding   # fetched external proxy data (Tier-3 grounding)

# Tar dirs (build_corrected_manifest + phash substrate)
if [ -n "${WSF_TAR_DIRS:-}" ]; then
  IFS=':' read -r -a TAR_DIRS <<< "$WSF_TAR_DIRS"
else
  TAR_DIRS=( "$V2DATA/corrected_crops/google" "$V2DATA/corrected_crops/apple"
             "$V2DATA/corrected_crops/mapillary_pano"
             "$V2DATA/corrected_crops/mapillary_sequence" )
  if [ "$MS" = M3 ]; then TAR_DIRS+=( "$V2DATA/expansion_crops/mapillary_expansion" ); fi
  if [ "$MS" = M2 ]; then
    echo "FATAL: at M2 (fov72 swap) WSF_TAR_DIRS must be set explicitly — the fov72"
    echo "crop set is not the default tar layout. See v2/WSF_RUNBOOK.md §M2."
    exit 1
  fi
fi

G6_VARIANTS=${WSF_G6_VARIANTS:-7b_v2}
G6_POPS=( m1_pooled within_corrected_google within_corrected_apple within_seq )
if [ "$MS" = M3 ]; then G6_POPS+=( within_expansion ); fi

WEBHOOK_URL=$($GREP -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'" || true)

# FINCH drop is a RECORDED constant of the v2 run set (user decision
# 2026-07-31 + v2/PIPELINE_AUDIT.md §3): s09b never runs from this driver
# (every run_pipeline range stops at --end 8 / restarts at 11).
export WSF_SKIP_S09B=1

# ---------------------------------------------------------------------------
# Two-GPU device pinning (LAUNCH_PLAN two-GPU policy; _run_v2_finalize.sh
# idiom): resolve each card ONCE by UUID (nvidia-smi index order is not
# boot-stable), then export CUDA_VISIBLE_DEVICES per lane — 5090 = 7b lanes +
# heavy geometry, 4090 = partner lanes. Single-GPU fallback: the 4090 pin
# falls back to the 5090 (or default visibility) and everything runs
# sequentially — the driver is strict-sequential either way, so per-DEVICE
# one-job (F9) holds by construction.
# ---------------------------------------------------------------------------
GPU_5090=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' '/5090/{print $1; exit}')
GPU_4090=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' '/4090/{print $1; exit}')
pin_gpu(){ local want="${1:-none}"
  case "$want" in
    5090) if [ -n "$GPU_5090" ]; then export CUDA_VISIBLE_DEVICES="$GPU_5090"
          else unset CUDA_VISIBLE_DEVICES; fi ;;
    4090) if [ -n "$GPU_4090" ]; then export CUDA_VISIBLE_DEVICES="$GPU_4090"
          elif [ -n "$GPU_5090" ]; then export CUDA_VISIBLE_DEVICES="$GPU_5090"
          else unset CUDA_VISIBLE_DEVICES; fi ;;
    none|*) unset CUDA_VISIBLE_DEVICES ;;
  esac; }
# 7b_v2 -> 5090 (anchor + heavy); aim_v2/vjepa2_v2 -> 4090 (partner lanes)
pin_gpu_for_variant(){ case "$1" in 7b_v2) pin_gpu 5090 ;; *) pin_gpu 4090 ;; esac; }

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
warn(){ say "WARN: $*"; }
die(){ say "FATAL: $*"; post ":x: wsf-v2 FATAL: $*"; exit 1; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1" 2>/dev/null) || return 0
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1
  return 0; }

# artifact predicates: plain path -> test -s; "g:<glob>" -> any non-empty match
have(){ local a="$1"
  if [ "${a:0:2}" = "g:" ]; then
    local f; for f in ${a:2}; do [ -s "$f" ] && return 0; done; return 1
  fi
  [ -s "$a" ]; }
stat_of(){ if have "$1"; then echo "PRESENT"; else echo "missing"; fi; }
need(){ local a="$1" what="${2:-$1}"
  if have "$a"; then return 0; fi
  if [ "$DRY" = 1 ]; then say "  [dry] prerequisite MISSING: $what ($a)"; return 0; fi
  die "prerequisite missing: $what ($a)"; }

# one-job-per-DEVICE wait (F9): with a pin active only the pinned card is
# polled — a foreign job on the OTHER card must not stall this lane.
gpu_wait(){ [ "$DRY" = 1 ] && return 0
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local devargs=()
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && devargs=( -i "$CUDA_VISIBLE_DEVICES" )
  while nvidia-smi "${devargs[@]}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | $GREP -q .; do
    say "GPU busy (foreign compute process on ${CUDA_VISIBLE_DEVICES:-any device}) — one GPU job per device; waiting 60 s"
    sleep 60
  done; }

# quiet_box [FLOOR_GB] — optional per-call floor override (k=200 s05 uses 105
# per s05_ram_projection.md §4); default stays WSF_MIN_FREE_GB (90).
quiet_box(){ [ "$DRY" = 1 ] && return 0
  local floor=${1:-${WSF_MIN_FREE_GB:-90}}
  local avail; avail=$(free -g | awk '/^Mem:/{print $7}')
  if [ "${avail:-0}" -lt "$floor" ]; then
    if [ "${WSF_ALLOW_BUSY:-0}" = 1 ]; then
      warn "only ${avail} GB RAM available (<$floor) — continuing (WSF_ALLOW_BUSY=1)"
    else
      die "quiet box required: only ${avail} GB RAM available (<$floor floor). Stop other lanes or set WSF_ALLOW_BUSY=1."
    fi
  fi; }

# step NAME ARTIFACT GPU(0|1) CMD...
#   skip if ARTIFACT present; dry-print; else run (logged), then re-verify ARTIFACT.
step(){ local name="$1" art="$2" gpu="$3"; shift 3
  if have "$art"; then say "SKIP  $name — artifact present ($art)"; return 0; fi
  if [ "$DRY" = 1 ]; then
    say "PLAN  $name  [artifact: $art = $(stat_of "$art")]"
    say "      \$ $*"
    return 0
  fi
  [ "$gpu" = 1 ] && gpu_wait
  local lf=$LOGDIR/${name//[^A-Za-z0-9._-]/_}.log
  say "START $name -> $lf"
  local rc=0
  $NI "$@" >>"$lf" 2>&1 || rc=$?
  if [ $rc -ne 0 ]; then die "$name failed rc=$rc — see $lf"; fi
  have "$art" || die "$name finished rc=0 but its artifact is missing/empty: $art"
  say "DONE  $name"; }

# run a sub-driver (already strict-sequential + artifact-gated internally).
# Accepts ONE OR MORE terminal artifacts — the sub-driver is skipped only when
# ALL of them are present (per-variant terminal gating: a sub-driver that
# silently skips a variant must never be frozen "done" by the last variant's
# artifact alone).
subdriver(){ local name="$1" script="$2"; shift 2
  [ -f "$script" ] || die "sub-driver missing: $script"
  if [ -n "${V2_MILESTONE:-}" ] && ! $GREP -q "V2_MILESTONE" "$script"; then
    die "sub-driver $script has no V2_MILESTONE support but milestone=$MS — it would read/write the WRONG (unsuffixed) outputs dirs. Extend the sub-driver first (see WSF_RUNBOOK)."
  fi
  [ $# -ge 1 ] || die "subdriver $name: no terminal artifact given"
  local a all=1
  for a in "$@"; do have "$a" || { all=0; break; }; done
  if [ "$all" = 1 ]; then say "SKIP  $name — all terminal artifact(s) present ($*)"; return 0; fi
  if [ "$DRY" = 1 ]; then
    say "PLAN  $name  \$ bash $script"
    for a in "$@"; do say "      [terminal artifact: $a = $(stat_of "$a")]"; done
    return 0
  fi
  say "START sub-driver $name ($script)"
  local rc=0
  /usr/bin/bash "$script" || rc=$?
  return $rc; }

banner(){ say "==================================================================="
  say "$*"
  say "==================================================================="; }

# ---------------------------------------------------------------------------
# --clean-milestone-dir: §4 Phase-M stale-artifact deletion list (fallback /
# disk-reclaim utility; per-milestone dirs already isolate structurally)
# ---------------------------------------------------------------------------
CLEAN_GLOBS=( "graph_*.npz" "checkpoints_*snn*" "leiden_*.npy" "leiden_*.meta.json"
  "cluster_labels_leiden.parquet" "cluster_labels_leiden_metadata.csv"
  "stability_summary.*" "leiden_stability_matrix.csv" "cluster_size_distributions.csv"
  "stable_cluster_summary.csv" "cluster_confidence.parquet" "cluster_medoids_res*.parquet"
  "hdbscan_mst_*" "hdbscan_sl_*" "hdbscan_full_*" "hdbscan_pointwise_labels.parquet"
  "hdbscan_*.csv" "finch_*" "umap_sample_*.parquet" "graph_stats.csv" "dr_*"
  "softmix_*" "persistent_homology_*" "clusterability_report*"
  "intrinsic_dim_crosscheck_*" "tooling_sensitivity_*" "id_extra_*"
  "cross_method_consensus*" "cross_paradigm_support*" "config_benchmark*"
  "canonical_config.json" "geometry_concordance_*" "cluster_spatial_validation*"
  "cluster_nuisance_control*" "cluster_location_weighted*" "negative_control_*"
  "stl_point_validation*" "stl_enrichment_*" "external_validation_summary_*"
  "cluster_signatures_summary.parquet" "master_per_image*.parquet"
  "localizability_*" "gradient_*" "ws1_*" "stl_partition_sweep*" "stl_geometry*"
  "stl_knn_purity*" "stl_edges*" "stl_localizability_by_type*" "stl_concordance_report*" )
if [ -n "$CLEAN_DIR" ]; then
  case "$(basename "$CLEAN_DIR")" in outputs_v2_*) : ;; *)
    echo "refusing: --clean-milestone-dir only operates on outputs_v2_* dirs"; exit 1 ;; esac
  [ -d "$CLEAN_DIR" ] || { echo "no such dir: $CLEAN_DIR"; exit 1; }
  echo "Stale-artifact deletion list against: $CLEAN_DIR"
  n=0
  for g in "${CLEAN_GLOBS[@]}"; do
    for f in "$CLEAN_DIR"/$g; do
      [ -e "$f" ] || continue
      n=$((n+1))
      if [ "$CLEAN_YES" = 1 ]; then rm -rf -- "$f"; echo "deleted: $f"
      else echo "would delete: $f"; fi
    done
  done
  echo "$n matching artifact(s). (kept always: manifest.parquet, embeddings mmap+shape, sidecars, V2_ALIGNMENT_ATTESTED.marker, gates/, dedup/)"
  [ "$CLEAN_YES" = 1 ] || echo "re-run with --yes to delete."
  exit 0
fi

# ---------------------------------------------------------------------------
# Phase 0 — substrate
# ---------------------------------------------------------------------------
phase0(){
  banner "PHASE 0 — substrate (milestone $MS; dirs: ${O[7b_v2]}, ${O[aim_v2]}, ${O[vjepa2_v2]})"

  # -- preflight ------------------------------------------------------------
  local f
  for f in "$PY_BAUK" "$PY_RAPIDS"; do
    [ -x "$f" ] || die "conda python missing: $f"
  done
  # the s07i/s09 in-module GPU-MST spawns need the conda front-end on PATH
  # (condabin exported in the preamble) — verify it actually resolves
  command -v conda >/dev/null 2>&1 \
    || die "conda not resolvable on PATH ($CONDABIN missing?) — the s07i/s09 GPU-MST 'conda run -n rapids_umap' spawns would FileNotFoundError"
  [ -x "$PY_VLM" ] || warn "vlm_gemma4 python missing ($PY_VLM) — required only at phase 6"
  for f in "$PIPE/_run_ws12_v2.sh" "$PIPE/_run_stats_extension_v2.sh" \
           "$PIPE/_run_vlm_v2.sh" "$PIPE/_run_ws3d_v2.sh" \
           "$REPO/scripts/archive_ingestion/v2_reconcile.py" \
           "$REPO/scripts/archive_ingestion/build_corrected_manifest.py" \
           "$REPO/scripts/one_off/build_cross_variant_rowmap_v2.py"; do
    [ -f "$f" ] || die "required file missing: $f"
  done
  for f in "$CROP_AUDIT/o2_source_purity_table.csv" "$CROP_AUDIT/o2b_spatial_null.json" \
           "$CROP_AUDIT/o3b_id_protocol.json" "$HOLDOUT"; do
    [ -s "$f" ] || die "v1 calibration artifact missing: $f"
  done
  local d
  for d in "${TAR_DIRS[@]}"; do
    if [ ! -d "$d" ]; then
      if [ "$DRY" = 1 ]; then say "  [dry] tar dir MISSING: $d"; else die "tar dir missing: $d"; fi
    fi
  done
  if [ -n "${CROSS_VARIANT_ALIGNMENT:-}" ] && [ "$CROSS_VARIANT_ALIGNMENT" = "$V1_ROWMAP" ]; then
    die "CROSS_VARIANT_ALIGNMENT points at the v1 rowmap — FORBIDDEN on v2 rows"
  fi
  say "preflight: tar dirs = ${TAR_DIRS[*]}"
  say "preflight: disk state:"; df -h "$REPO" "$V2DATA" 2>/dev/null | tee -a "$MAIN" || true

  # config contract checks (cheap imports; also exercised in --dry-run)
  local v
  for v in "${VARIANTS[@]}"; do
    LANDSCAPE_VARIANT=$v REDUCTION_TAG=${TAG[$v]} "$PY_BAUK" - "$v" "${TAG[$v]}" "${O[$v]}" <<'PY' \
      || die "config contract check failed for variant $v"
import sys, config
v, t, o = sys.argv[1:4]
assert config.OUTPUT_DIR == o, f"OUTPUT_DIR {config.OUTPUT_DIR} != expected {o}"
assert config.active_reduction_tag() == t
assert config.PRUNE_ALWAYS is True, "PRUNE_ALWAYS must be True under *_v2 (registered)"
print(f"config OK: {v}/{t} -> {config.OUTPUT_DIR}")
PY
  done
  # B2 guard must FIRE when REDUCTION_TAG is unset under *_v2
  if env -u REDUCTION_TAG LANDSCAPE_VARIANT=7b_v2 "$PY_BAUK" -c \
       "import config; config.active_reduction_tag()" >/dev/null 2>&1; then
    die "B2 guard NOT active: active_reduction_tag() succeeded with REDUCTION_TAG unset under 7b_v2"
  fi
  say "config contract + B2 guard: OK"

  # -- battery certification gate (M10) --------------------------------------
  if [ "${WSF_SKIP_BATTERY_CHECK:-0}" != 1 ]; then
    local base=$SYNTH_ROOT/synthetic_validation_report.json
    local dc=$SYNTH_ROOT/synthetic_validation_report_dedupcert.json
    if [ "$DRY" = 1 ]; then
      say "  [dry] battery reports: base=$(stat_of "$base") dedupcert=$(stat_of "$dc")"
    else
      for f in "$base" "$dc"; do
        [ -s "$f" ] || die "battery certification report missing: $f — run synthetic_validation.py (full battery + --datasets dedupcert_continuum,dedupcert_blobs --report-suffix dedupcert) BEFORE any verdict-bearing phase (M10). Heavy: needs an explicit user go."
        "$PY_BAUK" - "$f" <<'PY' || die "battery report $f has FAIL cells — fix before launch (M10)"
import json, sys
r = json.load(open(sys.argv[1]))
assert r["summary"]["FAIL"] == 0, r["summary"]
print(f"battery OK: {sys.argv[1].rsplit('/',1)[-1]} {r['summary']}")
PY
      done
    fi
  else
    warn "WSF_SKIP_BATTERY_CHECK=1 — battery-certification gate bypassed (DEV ONLY)"
  fi

  # -- write-protect registered v1 artifacts (B21/o2b/o3b overwrite class) ---
  if [ "$DRY" = 1 ]; then
    say "PLAN  chmod -R a-w on registered v1 artifact dirs (crop_audit, axis_atlas, axes_extra, archetypes, qc, vlm_characterization, ws3d)"
  else
    for d in "$CROP_AUDIT" "$PIPE/outputs/axis_atlas" "$PIPE/outputs/axes_extra" \
             "$PIPE/outputs/archetypes" "$PIPE/outputs/qc" \
             "$PIPE/outputs/vlm_characterization" "$PIPE/outputs/ws3d"; do
      [ -e "$d" ] && chmod -R a-w "$d" 2>/dev/null || true
    done
    say "registered v1 artifacts write-protected (undo: chmod -R u+w <dir>)"
  fi

  # -- stale-state assert: no s03/s04 artifacts without a manifest -----------
  for v in "${VARIANTS[@]}"; do
    if [ ! -s "${O[$v]}/manifest.parquet" ]; then
      if have "g:${O[$v]}/neighbors_k*.npy" || have "g:${O[$v]}/graph_*.npz"; then
        die "${O[$v]} holds s04/s05 artifacts but NO manifest — stale state; clean the dir (or --clean-milestone-dir) before launch"
      fi
    fi
  done

  # -- 0.1 completeness proof -------------------------------------------------
  step "p0.v2_reconcile" "g:$LOGDIR/p0.v2_reconcile.done" 0 \
    /usr/bin/bash -c "cd '$REPO/scripts/archive_ingestion' && '$PY_BAUK' v2_reconcile.py && date > '$LOGDIR/p0.v2_reconcile.done'"

  # -- 0.2 manifests + attestation markers (B1/M1) ----------------------------
  local tarargs=()
  for d in "${TAR_DIRS[@]}"; do tarargs+=( --tar-dir "$d" ); done
  for v in "${VARIANTS[@]}"; do
    step "p0.manifest.$v" "${O[$v]}/V2_ALIGNMENT_ATTESTED.marker" 0 \
      env LANDSCAPE_VARIANT=$v REDUCTION_TAG=${TAG[$v]} \
      "$PY_BAUK" "$REPO/scripts/archive_ingestion/build_corrected_manifest.py" \
        --variant "$v" --out-dir "${O[$v]}" "${tarargs[@]}" --write-marker
    need "${O[$v]}/manifest.parquet" "v2 manifest ($v)"
  done

  # -- 0.2b int32 edge-ceiling preflight (launch blocker #2) — HARD GATE ------
  # check_edge_ceilings.py vs the REAL frozen N (parquet footer, O(1)), all
  # three kNN-graph walkers (s09_gpu_mst / s07i / s07n) at the ONE k they run
  # at in this campaign: k=50 (the phase-2 pin; clean ceiling N<=21,474,836
  # for all three — at ~21M, k=100 is already WARN for s09/s07i (silent-
  # garbage symmetrization zone) and FAIL for s07n). Runs on EVERY invocation
  # (never artifact-skipped) so a manifest rebuild is always re-checked;
  # any FAIL -> die. The tool also self-refuses if a consumer's in-code guard
  # changed (stale-model anchors).
  mkdir -p "$GATES"
  for v in "${VARIANTS[@]}"; do
    if [ "$DRY" = 1 ]; then
      say "PLAN  p0.edge_ceilings.$v  \$ check_edge_ceilings.py --manifest ${O[$v]}/manifest.parquet --k 50 --consumers s09_gpu_mst s07i_persistent_homology s07n_geodesics"
    else
      say "START p0.edge_ceilings.$v (hard preflight, k=50)"
      $NI "$PY_BAUK" "$PIPE/check_edge_ceilings.py" \
        --manifest "${O[$v]}/manifest.parquet" --k 50 \
        --consumers s09_gpu_mst s07i_persistent_homology s07n_geodesics \
        --json "$GATES/edge_ceilings_${v}.json" \
        >>"$LOGDIR/p0.edge_ceilings.log" 2>&1 \
        || die "edge-ceiling preflight FAILED for $v — the frozen N overflows an int32 consumer bound at k=50 (see $LOGDIR/p0.edge_ceilings.log; report $GATES/edge_ceilings_${v}.json)"
      say "DONE  p0.edge_ceilings.$v"
    fi
  done

  # -- 0.3 cross-variant rowmap (M2; hub = 7b_v2, image_uid exact join) -------
  step "p0.rowmap" "$ALIGN" 0 \
    env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
    "$PY_BAUK" "$REPO/scripts/one_off/build_cross_variant_rowmap_v2.py" --out "$ALIGN"

  # -- 0.4 phash sidecar (M3.1: streaming pass + consolidate) -----------------
  step "p0.phash" "$PHASH_SIDECAR" 0 \
    /usr/bin/bash -c "cd '$PIPE' && '$PY_BAUK' -m v2_dedup.phash $(printf -- '--tar-dir %q ' "${TAR_DIRS[@]}") --out-dir '$DEDUP/phash' --workers ${WSF_PHASH_WORKERS:-8} && '$PY_BAUK' -m v2_dedup.phash --out-dir '$DEDUP/phash' --consolidate"

  # -- 0.4b content gate — SCOPE = additive sources (user plan 2026-08-01:
  # CORE-FIRST). The gate was designed for and is REQUIRED whenever flickr/
  # commons rows are in the corpus (WSF_CORPUS=additive); the CORE corpus
  # (street-level lanes only, the default WSF_CORPUS=core) freezes without it —
  # its membership = manifests + attested exclusions + dedup, v1-style. The
  # expansion identity-suspect exclusions (62 frames) are NOT gate-dependent:
  # they ride their own parquet and are ALWAYS applied.
  GATE_ARGS=(--exclusion-list "$REPO/v2_data/expansion_crops/mapillary_expansion/expansion_identity_suspects.parquet")
  if [ "${WSF_CORPUS:-core}" = "additive" ]; then
    need "$HUB/content_gate/content_gate.parquet" "content-gate parquet (REQUIRED for an additive-inclusive corpus)"
    need "$HUB/content_gate/CONTENT_GATE_CERTIFIED.marker" "content-gate certification marker"
    GATE_ARGS+=(--content-gate "$HUB/content_gate/content_gate.parquet")
  else
    say "p0: CORE corpus scope — content gate deferred to the additive phase (identity-suspect exclusions still applied)"
  fi

  # -- 0.5 dedup selector (M3.2: registered G6 population rowsets, dev part) --
  # exclusion parquets are REQUIRED wiring (adversarial-review fix): without
  # them the selector draws every population rowset from the UNFILTERED
  # manifest (selector.py applies filters before partition/population/dedup
  # and records them in stage_counts).
  step "p0.selector" "$DEDUP/selector_report.json" 0 \
    env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
    "$PY_BAUK" -m v2_dedup.selector --variant 7b_v2 --partition dev \
      --phash "$PHASH_SIDECAR" \
      "${GATE_ARGS[@]}"
  need "g:$DEDUP/population_m1_pooled_dev_deduped.npy" "selector population rowsets"

  say "PHASE 0 complete."
}

# ---------------------------------------------------------------------------
# Phase 1 — per-variant SUBSTRATE (s02 normalize -> s03 pca256 baseline ->
# s04 GPU FAISS kNN). GEOMETRY-FIRST RESEQUENCING (2026-07-31, LAUNCH_PLAN
# Phase G): s05+ (the clustering chain) moved to phase 3 — phase 2 geometry
# consumes ONLY the s04 kNN arrays + mmaps built here.
# ---------------------------------------------------------------------------
phase1(){
  banner "PHASE 1 — substrate per variant: s02 -> s04 (7b_v2 -> aim_v2 -> vjepa2_v2)"
  local v
  for v in "${VARIANTS[@]}"; do
    local t=${TAG[$v]} out=${O[$v]}
    local ENV=( env LANDSCAPE_VARIANT=$v REDUCTION_TAG=$t )
    say "--- variant $v / $t${LBL[$v]} -> $out"
    need "$out/V2_ALIGNMENT_ATTESTED.marker" "phase-0 attestation ($v)"
    # LAUNCH_PLAN device table G1: 7b s04 on the 5090, partners on the 4090
    pin_gpu_for_variant "$v"

    quiet_box   # s04 keeps ~50 GB host resident (best_sim/best_idx; audit)

    # 1.1 s02 -> s04. NEVER --start 1 (s01 is v1-only; the v2 manifest comes
    # from build_corrected_manifest). s04 computes kmax once and slices all
    # k in {50,100,200}; k=100 is the Leiden/s05 reference, k=50 the
    # perturbation axis AND the pinned topology/geodesic k (phase 2).
    step "p1.$v.s02_04" "$out/neighbors_k100_$t.npy" 1 \
      "${ENV[@]}" "$PY_BAUK" run_pipeline.py --start 2 --end 4
    need "$out/embeddings_normed.mmap" "s02 mmap ($v)"
    need "$out/neighbors_k50_$t.npy"  "s04 kNN k=50 ($v — the phase-2 topology/geodesic k)"
    need "$out/neighbors_k200_$t.npy" "s04 kNN k=200 ($v — the k-perturbation graph axis)"
  done
  pin_gpu none
  say "PHASE 1 complete."
}

# ---------------------------------------------------------------------------
# Phase 2 — GEOMETRY (LAUNCH_PLAN Phase G; the reframe's priority order).
# Everything here reads ONLY the phase-1 substrate (mmaps + s04 kNN +
# manifest/sidecars) — no clustering artifact exists yet. Steps whose modules
# ALSO read clustering artifacts were verified line-by-line and are handled:
#   * s09 HDBSCAN: _contingency_vs_leiden self-skips per missing Leiden run
#     (s09_hdbscan_aux.py:127) — the contingency CSV is backfilled in phase 3.
#   * s07g clusterability STAYS in phase 3: its two certified gap instruments
#     read the ref-Leiden K (s07g_clusterability.py:212,:289 — guarded loads
#     that return None pre-Leiden); running it here would freeze a GUTTED
#     verdict under the artifact gate. s07i (here) still precedes it, so the
#     registered s07i-BEFORE-s07g order is preserved.
#   * s07h needs Leiden+HDBSCAN+softmix -> phase 3; its cluster-free
#     PRECURSOR (the s09 density paradigm + MST cache) runs here (G3 slot).
#   * s07l partition-AMI axis needs both variants' Leiden -> stays phase 3.
# ---------------------------------------------------------------------------
phase2(){
  banner "PHASE 2 — GEOMETRY (Phase G; milestone $MS; 7b on 5090, partners on 4090)"
  local ENV7=( env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 )
  export CROSS_VARIANT_ALIGNMENT=$ALIGN
  need "$ALIGN" "v2 rowmap (s07n concord + axis-atlas MCCA)"
  local v
  for v in "${VARIANTS[@]}"; do
    local t=${TAG[$v]} out=${O[$v]}
    local ENV=( env LANDSCAPE_VARIANT=$v REDUCTION_TAG=$t )
    say "--- geometry: $v / $t${LBL[$v]}"
    need "$out/V2_ALIGNMENT_ATTESTED.marker" "phase-0 attestation ($v)"
    need "$out/neighbors_k50_$t.npy" "s04 kNN k=50 ($v)"
    pin_gpu_for_variant "$v"

    # G2: full-data H0. k=50 PIN — edge-ceiling forced (check_edge_ceilings.py:
    # s09_gpu_mst/s07i clean ceiling N<=21,474,836 @k50; k=100 is the WARN
    # silent-garbage symmetrization zone at ~21M, k=200 FAIL).
    step "p2.$v.s07i" "$out/persistent_homology_$t.json" 1 \
      "${ENV[@]}" "$PY_BAUK" s07i_persistent_homology.py --k 50
    # G3: HDBSCAN density paradigm — the s07h PRECURSOR + s07g's noise input;
    # the cached MSTs feed s07k. HDBSCAN_KNN_K=50 pins the MST k (same edge
    # ceiling); min_samples clamps to k-1=49 in-module (s09_hdbscan_aux:243).
    step "p2.$v.s09_hdbscan" "$out/hdbscan_pointwise_labels.parquet" 1 \
      "${ENV[@]}" env HDBSCAN_KNN_K=50 "$PY_BAUK" s09_hdbscan_aux.py
    # ID cross-checks (CPU, streamed over the s04 kNN; cluster-free)
    step "p2.$v.s07j" "$out/intrinsic_dim_crosscheck_$t.json" 0 \
      "${ENV[@]}" "$PY_BAUK" s07j_id_crosscheck.py
    step "p2.$v.s07m" "$out/id_extra_$t.json" 0 \
      "${ENV[@]}" "$PY_BAUK" s07m_id_extra.py
    # s07n geodesics `all` (CPU Dijkstra; verdict stages REFUSE without the
    # battery marker — surfaced here early). k=50 PIN — edge-ceiling forced
    # (s07n upfront 2*n*k<2^31 refusal: k=50 passes to N<=21,474,836 with ~2%
    # headroom at 21M; k=100 FAILs; check_edge_ceilings.py Q6).
    need "$PIPE/GEODESIC_BATTERY_CERTIFIED.marker" "s07n certification marker (run: s07n_geodesics.py certify)"
    step "p2.$v.s07n_all" "$out/geodesics/$t/report.md" 0 \
      "${ENV[@]}" "$PY_BAUK" s07n_geodesics.py all --k 50

    # G6 population battery (gate-carrying variants only, default 7b_v2):
    # self-contained subset-injection route — its OWN subset s04/s05/s06, no
    # dependency on the main clustering chain; phase-3 s07g --g6 and the
    # phase-7 harvest read its reports.
    case " $G6_VARIANTS " in *" $v "*) g6_battery "$v" ;; esac
  done

  # G4: cross-model geodesic concordance (CPU; restricted registered pair set,
  # audit §4.6): 7b<->vjepa2 headline through the v2 rowmap; the AIM
  # falsifier pair is DEFER-by-default (WSF_S07N_AIM=1 to run); the
  # within-model ceiling pair (native vs pca256) is data-gated on a pca256
  # s04 kNN, which the v2 build plan does not produce.
  pin_gpu none   # s07n concord is CPU-only
  step "p2.s07n_concord.7b_vs_vjepa2" \
    "$HUB/geodesics/native4096/concord_7b_v2-native4096_vs_vjepa2_v2-native1664.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" s07n_geodesics.py concord --k 50 \
      --variant-a 7b_v2 --tag-a native4096 --variant-b vjepa2_v2 --tag-b native1664 \
      --alignment "$ALIGN"
  if [ "${WSF_S07N_AIM:-0}" = 1 ]; then
    step "p2.s07n_concord.7b_vs_aim" \
      "$HUB/geodesics/native4096/concord_7b_v2-native4096_vs_aim_v2-native4096.json" 0 \
      "${ENV7[@]}" "$PY_BAUK" s07n_geodesics.py concord --k 50 \
        --variant-a 7b_v2 --tag-a native4096 --variant-b aim_v2 --tag-b native4096 \
        --alignment "$ALIGN"
  else
    say "SKIP  p2.s07n_concord.7b_vs_aim (falsifier-only, audit §4.6 DEFER — WSF_S07N_AIM=1 to run)"
  fi
  if have "g:$HUB/neighbors_k*_pca256.npy"; then
    step "p2.s07n_concord.ceiling" \
      "$HUB/geodesics/native4096/concord_native4096_vs_pca256.json" 0 \
      "${ENV7[@]}" "$PY_BAUK" s07n_geodesics.py concord --k 50 \
        --variant-a 7b_v2 --tag-a native4096 --variant-b 7b_v2 --tag-b pca256
  else
    say "SKIP  p2.s07n_concord.ceiling — no pca256 s04 kNN on disk (not in the v2 build plan; run manually if ever produced)"
  fi

  # G3/G4: WS1/WS2 field + geometry layer (s15-s20; s19 GPU-only inside the
  # sub-driver). Moved up from the old phase-4 slot — every input (s04 kNN,
  # attestation, geodata sidecar) is substrate. Two accepted pre-clustering
  # consequences, both module-verified: s17's leiden_ref unit level is
  # OPTIONAL in-module (s17_admin_units.py:99 guarded) and absent here; s20's
  # STL block self-skips until s12 exists (both backfill-noted in phase 3).
  pin_gpu 5090   # heavy-geometry slot (s19) — the sub-driver spans all variants
  # PER-VARIANT terminal gating (adversarial-review fix): the sub-driver
  # `continue`s any variant whose kNN/attestation/geodata sidecar is missing
  # and still exits 0 — gating the whole invocation on the LAST variant's
  # ws1_* would freeze a partial run as "done" and wedge every re-run at the
  # per-variant `need`s below. Gate on EVERY variant's terminal s19 artifact
  # (ws1_unit_geometry.parquet — the last artifact the sub-driver hard-
  # requires; its s20 report is warn-only), and require the EXTERNAL geodata
  # sidecar (Phase-P lane, built by no wsf phase) up front for any variant
  # still incomplete, so a missing sidecar dies loudly HERE instead of
  # surfacing as a silent variant skip.
  for v in "${VARIANTS[@]}"; do
    if ! have "${O[$v]}/ws1_unit_geometry.parquet"; then
      need "${O[$v]}/geodata_enriched.parquet" "geodata sidecar ($v — external Phase-P lane; ws12 sub-driver skips the variant without it)"
    fi
  done
  local rc=0
  subdriver "ws12-v2" "$PIPE/_run_ws12_v2.sh" \
    "${O[7b_v2]}/ws1_unit_geometry.parquet" \
    "${O[aim_v2]}/ws1_unit_geometry.parquet" \
    "${O[vjepa2_v2]}/ws1_unit_geometry.parquet" || rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || die "ws12 sub-driver failed rc=$rc (rc=3 = it skipped a variant) — see ws12_v2.log"
    for v in "${VARIANTS[@]}"; do
      need "g:${O[$v]}/localizability_*" "s15 localizability ($v)"
      need "g:${O[$v]}/ws1_*" "WS1 geometry outputs ($v)"
    done
  fi

  # G4: numeric axis/archetype structures — engineering artifacts, NOT
  # interpretation (naming stays HALT/VLM-gated). Moved up from the old
  # phase-2 gate slot; the atlas MCCA needs all three mmaps + the rowmap.
  # (Community-mean interpretive fields are leiden_ref-guarded in-module,
  # make_axis_atlas.py:246 — appended by the phase-6 interpretation legs.)
  for v in "${VARIANTS[@]}"; do
    need "${O[$v]}/embeddings_normed.mmap" "s02 mmap ($v — the atlas MCCA needs all three)"
  done
  step "p2.axis_atlas" "$HUB/axis_atlas/axis_scores.parquet" 0 \
    "${ENV7[@]}" "$PY_BAUK" make_axis_atlas.py
  step "p2.axes_extra" "$HUB/axes_extra/axes_extra_scores_full.npy" 1 \
    "${ENV7[@]}" "$PY_BAUK" s_axes_extra.py --score-full
  step "p2.archetypes" "$HUB/archetypes/archetype_mixture_full.npy" 1 \
    "${ENV7[@]}" "$PY_BAUK" s_archetypes.py --assign-full

  # G4-END CHECKPOINT — pre-VLM nuisance-dominance screen (LAUNCH_PLAN wiring
  # item 4; replaces the old M1-gate role for INTERPRETATION): per-axis R^2
  # of the registered axis scores vs the pure-capture factors
  # (source/is_ugc/month/camera_type/crop_version); registered bar ALARM =
  # any joint R^2 > 0.5. An ALARM does NOT stop geometry — phase 6 refuses
  # the VLM spend on it.
  pin_gpu none
  step "p2.nuisance_screen" "$HUB/axes_nuisance_screen.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" axes_nuisance_screen.py
  if [ "$DRY" != 1 ] && [ -s "$HUB/axes_nuisance_screen.json" ]; then
    local nsv
    nsv=$("$PY_BAUK" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" \
          "$HUB/axes_nuisance_screen.json" 2>/dev/null || echo UNREADABLE)
    say "axes nuisance screen verdict: $nsv (ALARM blocks phase-6 VLM spend, not geometry)"
    [ "$nsv" = ALARM ] && post ":rotating_light: wsf-v2 axes nuisance screen = ALARM — VLM naming blocked until the axes are cleaned/re-derived."
  fi
  say "PHASE 2 complete."
}

# ---------------------------------------------------------------------------
# M1 gate checkpoint (D15) — runs at the END of phase 3 (moved from the old
# phase-2 slot, 2026-07-31 resequencing). SEMANTICS ANNOTATION
# (v2/ANALYSIS_REFRAME.md §2, via LAUNCH_PLAN Phase C): the gate verdict is
# REPORTED AS THE SUB-TEST — the checkpoint is a REGRESSION STOP for the
# rebuilt corpus (did the re-crop/re-extract regress the registered v1
# numbers?), NOT the finding's verdict; geometry (phase 2) is already on disk
# either way. The D15 machinery (--ack-gates, WSF_HALT, PHASE4_GO.ok) is
# byte-preserved.
# ---------------------------------------------------------------------------
gate_checkpoint(){
  banner "PHASE 3 GATE — $MS CHECKPOINT (scored on 7b_v2; dev partition, holdout excluded; regression-stop semantics)"
  local ENV7=( env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 )
  need "$HUB/leiden_native4096_k100_snn_jaccard_res100_seed0.npy" "7b_v2 ref Leiden"
  need "$ALIGN" "v2 rowmap"
  need "$HUB/axis_atlas/axis_scores.parquet" "phase-2 axis atlas (the scorer's G1/G3/G4 structures)"
  need "$HUB/axes_extra/axes_extra_scores_full.npy" "phase-2 axes_extra"
  need "$HUB/archetypes/archetype_mixture_full.npy" "phase-2 archetypes"
  export CROSS_VARIANT_ALIGNMENT=$ALIGN

  # 2.2 G2 transfer route: refit v1 axis scorers (corr >= 0.999 hard gate,
  # raw projectors npz disqualified), apply to the v2 mmap
  # artifact name matches the producer: v2_gates/transfer_axes.py:228 writes
  # transfer_axis_scorers.npz (a transfer_scorers* glob NEVER matches — the
  # fit would succeed and the step's post-verify would die on every relaunch)
  step "p2.transfer_fit" "g:$GATES/transfer_axis_scorers*.npz" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m v2_gates.transfer_axes fit --out-variant 7b_v2
  step "p2.transfer_apply" "$GATES/transfer_axis_scores_mcca.npy" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m v2_gates.transfer_axes apply --variant 7b_v2

  # 2.3 spatially-matched null on the realized M1 manifest (chance reference)
  step "p2.o2b" "$GATES/o2b_spatial_null.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" "$CROP_AUDIT/o2b_spatial_null.py" \
      --manifest "$HUB/manifest.parquet" \
      --leiden "$HUB/leiden_native4096_k100_snn_jaccard_res100_seed0.npy" \
      --out-dir "$GATES" --holdout exclude --holdout-json "$HOLDOUT"

  # 2.4 scorer self-validation against the committed v1 numbers (B9), then score
  step "p2.validate_v1" "$GATES/validation/o2_revalidation_report.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m v2_gates.score_gates validate-v1 --out-variant 7b_v2
  step "p2.score_gates" "$GATES/gates_report_${MS}_exclude.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m v2_gates.score_gates score --variant 7b_v2 \
      --milestone "$MS" --holdout exclude --holdout-json "$HOLDOUT"

  # 2.5 G7 (attribution evidence, never blocks): pinned o3b protocol on the
  # realized manifest + the Apple A0<->A1 paired-arm (arm 2 = fov swap at M2)
  step "p2.o3b" "$GATES/o3b_id_protocol.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" "$CROP_AUDIT/o3b_id_protocol.py" \
      --manifest "$HUB/manifest.parquet" --mmap "$HUB/embeddings_normed.mmap" \
      --marginal-from-manifest --holdout exclude --holdout-json "$HOLDOUT" \
      --out-dir "$GATES"
  step "p2.o3b_arm1" "$GATES/o3b_paired_arms.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" "$CROP_AUDIT/o3b_paired_arms.py" arm1 \
      --v2-manifest "$HUB/manifest.parquet" --v2-mmap "$HUB/embeddings_normed.mmap" \
      --holdout exclude --holdout-json "$HOLDOUT" --out-dir "$GATES"

  # 2.6 D15 decision table (G6 verdict not yet delivered — phase 3 computes the
  # population runs; the phase-7 re-score attaches it). Exit 3 = HALT row fired.
  if [ "$DRY" = 1 ]; then
    say "PLAN  p2.decision_table  \$ score_gates decision_table --gates-report ... --g7-report ..."
  else
    local rc=0
    "${ENV7[@]}" "$PY_BAUK" -m v2_gates.decision_table \
      --gates-report "$GATES/gates_report_${MS}_exclude.json" \
      --g7-report "$GATES/o3b_paired_arms.json" --variant 7b_v2 \
      >>"$LOGDIR/p2.decision_table.log" 2>&1 || rc=$?
    if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then die "decision_table crashed rc=$rc"; fi
    need "$GATES/decision_table.json" "decision table"
    say "decision table emitted (rc=$rc$( [ $rc -eq 3 ] && echo ' — HALT: G1/G4/G5 fail or unscorable gate' ))"
    [ -s "$GATES/decision_table.md" ] && sed 's/^/    | /' "$GATES/decision_table.md" | tee -a "$MAIN"
  fi

  # 2.7 THE CHECKPOINT (D15 rule): stop unless explicitly acknowledged.
  if [ "$DRY" = 1 ]; then
    say "PLAN  checkpoint: STOP here unless --ack-gates $MS; on ack + no-HALT write $GATES/PHASE4_GO.ok"
    return 0
  fi
  if [ "$ACK_GATES" != "$MS" ]; then
    banner "GATE CHECKPOINT ($MS) — DRIVER STOPPED (by design, D15; regression-stop semantics, ANALYSIS_REFRAME §2)"
    say "Read: $GATES/decision_table.md  (+ gates_report_${MS}_exclude.json)"
    say "The verdict is the registered SUB-test on the rebuilt corpus — a FAIL is a"
    say "regression signal (re-crop/re-extract broke a v1-calibrated number), not the"
    say "finding's verdict; the phase-2 geometry results stand on disk either way."
    say "Then relaunch with:  --milestone $MS --ack-gates $MS   to continue to phases 4-7."
    say "A G1/G4/G5 FAIL wrote $GATES/WSF_HALT.json — phase 6 (interpretation/VLM) stays"
    say "machine-blocked until a decision_table re-run no longer halts. Phases 4-5"
    say "(WS1/2 verify, stats) remain runnable with --ack-gates — they are"
    say "measurement, not interpretation."
    post ":vertical_traffic_light: wsf-v2 $MS gate checkpoint reached — decision table emitted; driver stopped awaiting --ack-gates $MS."
    exit 0
  fi
  say "--ack-gates $MS acknowledged by operator."
  if [ -s "$GATES/WSF_HALT.json" ]; then
    warn "WSF_HALT.json present — continuing to phases 4-5 ONLY; phase 6 is machine-blocked."
  else
    if [ ! -f "$GATES/PHASE4_GO.ok" ]; then
      { echo "written by _run_wsf_v2.sh on --ack-gates $MS at $(date '+%F %T')"
        echo "decision_table.json halt=false (G1/G4/G5 pass); operator acknowledgement recorded."
      } > "$GATES/PHASE4_GO.ok"
      say "PHASE4_GO.ok written -> interpretation (phase 6) unlocked (still needs --ack-vlm)."
    fi
  fi
}

# ---------------------------------------------------------------------------
# G6 population battery (invoked from phase 2 — self-contained subset
# s04/s05/s06 injection route, independent of the main clustering chain) +
# Phase 3 — clustering-as-confirmation (LAUNCH_PLAN Phase C)
# ---------------------------------------------------------------------------
g6_battery(){
  local v=$1 t=${TAG[$1]} d=${DIM[$1]}
  local pop arm
  for pop in "${G6_POPS[@]}"; do
    # a population absent from this corpus (e.g. within_expansion at M1) was
    # recorded skipped_no_rows by the selector — skip if no rowset exists
    if ! have "$DEDUP/population_${pop}_dev_full.npy"; then
      say "G6: population $pop has no rowset (selector: no rows at $MS) — skipped"
      continue
    fi
    for arm in full deduped; do
      local name="g6_${v}_${pop}_dev_${arm}"
      local sdir=$SYNTH_ROOT/$name
      local SENV=( env LANDSCAPE_VARIANT=synthetic SYNTH_OUT=$sdir SYNTH_DIM=$d REDUCTION_TAG=native$d )
      local report=$sdir/clusterability_report_manifoldnull.json
      if have "$report"; then say "SKIP  G6 $name — verdict report present"; continue; fi
      local dedupflag=()
      [ "$arm" = deduped ] && dedupflag=( --deduped )
      # certified subset-injection route (export_subsets -> real steps)
      step "g6.$name.export" "$sdir/embeddings_normed_shape.json" 0 \
        env LANDSCAPE_VARIANT=$v REDUCTION_TAG=$t \
        "$PY_BAUK" -m v2_dedup.export_subsets --variant "$v" \
          --population "$pop" "${dedupflag[@]}" --partition dev --name "$name"
      step "g6.$name.s04" "$sdir/neighbors_k100_native$d.npy" 1 \
        "${SENV[@]}" "$PY_BAUK" s04_faiss_knn.py
      step "g6.$name.s07i" "$sdir/persistent_homology_native$d.json" 1 \
        "${SENV[@]}" "$PY_BAUK" s07i_persistent_homology.py
      step "g6.$name.s05" "$sdir/graph_snn_jaccard_k100_native$d.npz" 0 \
        "${SENV[@]}" env REFERENCE_ONLY=1 "$PY_BAUK" s05_graph.py
      step "g6.$name.s06" "$sdir/leiden_native${d}_k100_snn_jaccard_res100_seed0.npy" 1 \
        "${SENV[@]}" env REFERENCE_ONLY=1 LEIDEN_MAX_PARALLEL=1 "$PY_RAPIDS" s06_leiden.py
      # certified verdict instrument ONLY (--g6 pins manifold/modes/ensemble —
      # the argparse defaults are the retired descriptors)
      step "g6.$name.s07g" "$report" 0 \
        "${SENV[@]}" "$PY_BAUK" s07g_clusterability.py --g6 --subset-dir "$sdir"
    done
  done
}

phase3(){
  banner "PHASE 3 — CLUSTERING-AS-CONFIRMATION (Phase C; per variant, one GPU job per device)"
  export CROSS_VARIANT_ALIGNMENT=$ALIGN
  local v
  for v in "${VARIANTS[@]}"; do
    local t=${TAG[$v]} out=${O[$v]}
    local ENV=( env LANDSCAPE_VARIANT=$v REDUCTION_TAG=$t )
    local SUMMARY=$out/cluster_signatures_summary.parquet
    local LP=$out/cluster_labels_leiden.parquet
    say "--- clustering: $v / $t${LBL[$v]}"
    need "$out/V2_ALIGNMENT_ATTESTED.marker" "phase-0 attestation ($v)"
    need "$out/neighbors_k100_$t.npy" "phase-1 s04 kNN ($v)"
    pin_gpu_for_variant "$v"

    # 3.1 s05 graphs — SERIALIZED against everything heavy (quiet_box; the
    # driver's strict-sequential design means s05 never overlaps another
    # RAM-heavy step). Grid demotion (audit §4.3 + user 2026-07-31, dated):
    # `symmetric` type DROPPED — zero consumers (Leiden JOBS use snn_jaccard/
    # mutual/mutual_snn_jaccard; s09/s07i/s07n rebuild their own distance
    # graphs from the s04 arrays; grep-verified per audit §5.2), and dropping
    # it removes a ~100 GB-peak build slot. Gate = the LAST type in the
    # invocation order so a mid-build death re-runs (s05 internally skips
    # per-graph files already on disk).
    quiet_box
    step "p3.$v.s05_k100" "$out/graph_mutual_snn_jaccard_k100_$t.npz" 0 \
      "${ENV[@]}" "$PY_BAUK" s05_graph.py --k 100 \
        --graph-types snn_jaccard mutual mutual_snn_jaccard
    need "$out/graph_snn_jaccard_k100_$t.npz" "s05 snn_jaccard k100 ($v)"
    quiet_box
    step "p3.$v.s05_k50"  "$out/graph_snn_jaccard_k50_$t.npz" 0 \
      "${ENV[@]}" "$PY_BAUK" s05_graph.py --k 50  --graph-types snn_jaccard
    # k=200 snn_jaccard: floor RAISED to 105 GB (s05_ram_projection.md §4 —
    # r->0 bound 105.6 GB at 21.5M; swap is 0, an overshoot is an oomd kill).
    quiet_box 105
    step "p3.$v.s05_k200" "$out/graph_snn_jaccard_k200_$t.npz" 0 \
      "${ENV[@]}" "$PY_BAUK" s05_graph.py --k 200 --graph-types snn_jaccard
    # 3.2 GPU Leiden grid — rapids_umap env (baukultur has NO RAPIDS: silent
    # CPU). Env routing UNCHANGED (LAUNCH_PLAN wiring item on s06).
    step "p3.$v.s06_leiden" "$out/leiden_${t}_k100_snn_jaccard_res100_seed1.npy" 1 \
      "${ENV[@]}" env LEIDEN_MAX_PARALLEL=1 "$PY_RAPIDS" run_pipeline.py --only 6
    need "$out/leiden_${t}_k100_snn_jaccard_res100_seed0.npy" "ref Leiden seed0 ($v)"
    need "$LP" "leiden parquet ($v)"
    # 3.3 s09 contingency BACKFILL: the phase-2 (pre-Leiden) HDBSCAN run
    # could not emit hdbscan_vs_leiden_contingency.csv (its Leiden loads
    # self-skip, s09_hdbscan_aux.py:127). Under *_v2 the step always re-runs
    # from its per-setting label caches (cheap) and now finds the ref runs.
    need "$out/hdbscan_pointwise_labels.parquet" "phase-2 s09 HDBSCAN ($v)"
    step "p3.$v.s09_contingency" "$out/hdbscan_vs_leiden_contingency.csv" 0 \
      "${ENV[@]}" env HDBSCAN_KNN_K=50 "$PY_BAUK" s09_hdbscan_aux.py
    # 3.4 s07 stability + s07b confidence + s08 medoids. s09 already ran in
    # phase 2; s09b FINCH is REMOVED from the run set (user drop 2026-07-31 +
    # PIPELINE_AUDIT §3: no gate/criteria/prereg/Q1-Q4 consumer; hierarchy
    # verdict carried by s07i H0 + s09 leaf on the same MST substrate) — the
    # range STOPS at 8, never reaching 9/9.5.
    step "p3.$v.s07_08" "g:$out/cluster_medoids_res*.parquet" 1 \
      "${ENV[@]}" "$PY_BAUK" run_pipeline.py --start 7 --end 8
    # 3.5 reclaim transient graph .npz (consumed by s06; ~120 GB/variant)
    if [ "${WSF_DELETE_GRAPHS:-1}" = 1 ]; then
      if [ "$DRY" = 1 ]; then say "PLAN  delete $out/graph_*_$t.npz (WSF_DELETE_GRAPHS=1)"
      else
        rm -f "$out"/graph_*_"$t".npz
        say "deleted consumed graph .npz for $v (WSF_DELETE_GRAPHS=0 to keep)"
      fi
    fi
    # s10 UMAP-viz stays EXCLUDED (2026-07-16 trim: viz-only, never clusters).
    # 3.6 validation chain s11 -> s13 ONLY (adversarial-review fix): under
    # *_v2 s14 defaults require_gates=True (s14_final_assembly.py:610/618),
    # and its gate inputs (s11b nuisance_control, s07h cross_paradigm_support,
    # s09c softmix) are only produced by section 3.7 below — a first-pass
    # --end 14 was a GUARANTEED raise on every fresh run. s14 runs ONCE, as
    # the terminal --require-gates assembly after the rigor chain. Gate =
    # s13's LAST-written artifact (negative_control_pvalues.parquet,
    # s13_negative_controls.py:372 — written after the null-dists parquet);
    # the s12 artifacts are hard-checked below (s12b + the s20 backfill
    # consume stl_point_validation).
    step "p3.$v.s11_13" "$out/negative_control_pvalues.parquet" 1 \
      "${ENV[@]}" "$PY_BAUK" run_pipeline.py --start 11 --end 13
    need "g:$out/external_validation_summary_*.csv" "s12 external validation ($v)"
    need "$out/stl_point_validation.parquet" "s12 STL point sidecar ($v — s12b + s20-backfill input)"

    # 3.7 rigor finish (registered order; s07i/s07j/s07m already delivered by
    # phase 2 — required here as inputs, never re-run)
    step "p3.$v.s09c" "$out/softmix_summary_$t.csv" 1 \
      "${ENV[@]}" "$PY_BAUK" s09c_soft_mixture.py
    step "p3.$v.s11b" "$out/cluster_nuisance_control.parquet" 0 \
      "${ENV[@]}" "$PY_BAUK" s11b_nuisance_control.py
    step "p3.$v.s12b" "$out/stl_enrichment_summary.parquet" 0 \
      "${ENV[@]}" "$PY_BAUK" s12b_stl_enrichment.py
    # registered order s07i-BEFORE-s07g holds: s07i ran in phase 2 (k=50 pin)
    need "$out/persistent_homology_$t.json" "phase-2 s07i H0 ($v — feeds the s07g verdict)"
    step "p3.$v.s07g" "$out/clusterability_report_manifoldnull.json" 0 \
      "${ENV[@]}" "$PY_BAUK" s07g_clusterability.py --g6
    step "p3.$v.s07h" "$out/cross_paradigm_support.parquet" 1 \
      "${ENV[@]}" "$PY_BAUK" s07h_cross_paradigm.py
    step "p3.$v.s07e" "$out/cross_method_consensus.parquet" 0 \
      "${ENV[@]}" "$PY_BAUK" s07e_cross_method_consensus.py
    step "p3.$v.s07f" "$out/config_benchmark_scoreboard.csv" 0 \
      "${ENV[@]}" "$PY_BAUK" s07f_config_benchmark.py
    step "p3.$v.s11c" "$out/cluster_location_weighted.parquet" 0 \
      "${ENV[@]}" "$PY_BAUK" s11c_location_weighted.py

    # s14 terminal re-run SOLO (merges the rigor gates; ~50-70 GB peak).
    # Freshness gate: the summary must POSTDATE the s07h artifact.
    if [ -s "$SUMMARY" ] && [ "$SUMMARY" -nt "$out/cross_paradigm_support.parquet" ]; then
      say "SKIP  p3.$v.s14_terminal — summary postdates the rigor gates"
    else
      quiet_box
      if [ "$DRY" = 1 ]; then say "PLAN  p3.$v.s14_terminal (--require-gates, SOLO)"
      else
        say "START p3.$v.s14_terminal"
        local rc=0
        $NI "${ENV[@]}" "$PY_BAUK" s14_final_assembly.py --require-gates \
          >>"$LOGDIR/p3.$v.s14_terminal.log" 2>&1 || rc=$?
        [ $rc -eq 0 ] || die "terminal s14 ($v) failed rc=$rc"
        [ -s "$SUMMARY" ] && [ "$SUMMARY" -nt "$out/cross_paradigm_support.parquet" ] \
          || die "terminal s14 ($v) did not refresh $SUMMARY"
        say "DONE  p3.$v.s14_terminal"
      fi
    fi

    # s07k AFTER s07j (registered; s07j+s07m delivered by phase 2) — reads
    # the Leiden grid + the phase-2 MST caches, artifacts only
    need "$out/intrinsic_dim_crosscheck_$t.json" "phase-2 s07j ($v)"
    need "$out/id_extra_$t.json" "phase-2 s07m ($v)"
    step "p3.$v.s07k" "$out/tooling_sensitivity_$t.json" 0 \
      "${ENV[@]}" "$PY_BAUK" s07k_sensitivity.py
    # s20 STL-concordance BACKFILL: the phase-2 ws12 run predates s12, so its
    # STL block self-skipped (warn in the sub-driver); s12's sjoin sidecar
    # exists now — this run completes the report (s15-s19 inputs unchanged).
    step "p3.$v.s20_stl" "$out/stl_concordance_report.json" 0 \
      "${ENV[@]}" "$PY_BAUK" s20_stl_concordance.py
  done
  pin_gpu none

  # s07l last (CPU): cross-REPRESENTATION geometry through the v2 rowmap only.
  local ENV7=( env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 )
  step "p3.s07l.7b_vs_vjepa2" "g:$HUB/geometry_concordance_*vjepa2_v2*.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" s07l_geometry_concordance.py \
      --variant-a 7b_v2 --tag-a native4096 --variant-b vjepa2_v2 --tag-b native1664 \
      --alignment "$ALIGN"
  step "p3.s07l.7b_vs_aim" "g:$HUB/geometry_concordance_*aim_v2*.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" s07l_geometry_concordance.py \
      --variant-a 7b_v2 --tag-a native4096 --variant-b aim_v2 --tag-b native4096 \
      --alignment "$ALIGN"
  # within-model ceilings (native vs the diagnostic pca256 baseline; no rowmap)
  for v in "${VARIANTS[@]}"; do
    step "p3.s07l.ceiling.$v" "g:${O[$v]}/geometry_concordance_${TAG[$v]}_vs_pca256*.json" 0 \
      env LANDSCAPE_VARIANT=$v REDUCTION_TAG=${TAG[$v]} \
      "$PY_BAUK" s07l_geometry_concordance.py \
        --variant-a "$v" --tag-a "${TAG[$v]}" --variant-b "$v" --tag-b pca256
  done

  # -- 3.x interrogation Tier-1 diagnostics (M6; INTERROGATION_METHODS Tier-1) --
  # hubness + curvature + CAV run UNCONDITIONALLY on the anchor (they feed the
  # O5 substrate check, the boundary/neck reading, and the concept-direction
  # tables the gate narrative cites). LEACE is CONDITIONAL: the D15 G1/G4/G5-FAIL
  # action row triggers it (erased-mmap ~113 GB + an atlas re-run) — run it
  # unconditionally only with WSF_RUN_LEACE=1.
  step "p3.interro.hubness" "g:$HUB/interrogation/hubness_*${TAG[7b_v2]}*.json" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m interrogation.hubness --variant 7b_v2 --tag "${TAG[7b_v2]}"
  step "p3.interro.curvature" "g:$HUB/interrogation/curvature_*${TAG[7b_v2]}*.parquet" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m interrogation.curvature --variant 7b_v2 --tag "${TAG[7b_v2]}"
  step "p3.interro.cav" "g:$HUB/interrogation/concept_cavs*.parquet" 0 \
    "${ENV7[@]}" "$PY_BAUK" -m interrogation.cav --variant 7b_v2
  if [ "${WSF_RUN_LEACE:-0}" = 1 ]; then
    step "p3.interro.leace" "g:$HUB/erased/native*_noprovider*.json" 0 \
      "${ENV7[@]}" "$PY_BAUK" -m interrogation.leace --variant 7b_v2 --concept provider
  else
    say "SKIP  p3.interro.leace (conditional — D15 failure-action or WSF_RUN_LEACE=1)"
  fi

  # THE M1 GATE CHECKPOINT closes the phase (moved from the old phase-2 slot;
  # regression-stop semantics — see gate_checkpoint()). It may exit 0 here
  # awaiting --ack-gates.
  gate_checkpoint
  say "PHASE 3 complete."
}

# ---------------------------------------------------------------------------
# Phases 4/5 — sub-drivers (WS1/WS2, stats extension)
# ---------------------------------------------------------------------------
phase4(){
  banner "PHASE 4 — WS1/WS2 Tier-1 probes VERIFY (normally satisfied by phase 2 geometry; idempotent re-invoke)"
  # Geometry-first resequencing (2026-07-31): the ws12 sub-driver runs in
  # phase 2 (LAUNCH_PLAN G3/G4). This phase is kept as the artifact
  # verification + resume hook — subdriver() skips on the terminal artifact.
  pin_gpu 5090   # s19 is the only GPU job inside (heavy-geometry device)
  # PER-VARIANT terminal gating — same contract as the phase-2 invocation:
  # skip only when ALL variants' terminal s19 artifacts exist; require the
  # external geodata sidecar for any variant still incomplete (the sub-driver
  # would otherwise silently skip it and exit 0).
  local v
  for v in "${VARIANTS[@]}"; do
    if ! have "${O[$v]}/ws1_unit_geometry.parquet"; then
      need "${O[$v]}/geodata_enriched.parquet" "geodata sidecar ($v — external Phase-P lane; ws12 sub-driver skips the variant without it)"
    fi
  done
  local rc=0
  subdriver "ws12-v2" "$PIPE/_run_ws12_v2.sh" \
    "${O[7b_v2]}/ws1_unit_geometry.parquet" \
    "${O[aim_v2]}/ws1_unit_geometry.parquet" \
    "${O[vjepa2_v2]}/ws1_unit_geometry.parquet" || rc=$?
  pin_gpu none
  [ "$DRY" = 1 ] && return 0
  [ $rc -eq 0 ] || die "ws12 sub-driver failed rc=$rc (rc=3 = it skipped a variant) — see ws12_v2.log"
  for v in "${VARIANTS[@]}"; do
    need "g:${O[$v]}/localizability_*" "s15 localizability ($v)"
    need "g:${O[$v]}/ws1_*" "WS1 geometry outputs ($v)"
  done
  say "PHASE 4 complete."
}

phase5(){
  banner "PHASE 5 — stats extension v2 (sub-driver _run_stats_extension_v2.sh)"
  local rc=0
  subdriver "stats-ext-v2" "$PIPE/_run_stats_extension_v2.sh" "g:$HUB/stats_ext/*.md" || rc=$?
  [ "$DRY" = 1 ] && return 0
  [ $rc -eq 0 ] || die "stats sub-driver failed rc=$rc — see stats_extension_v2.log"
  need "g:$HUB/stats_ext/*" "v2 stats_ext outputs"
  say "PHASE 5 complete."
}

# ---------------------------------------------------------------------------
# Phase 6 — interpretation + VLM + ws3d (HALT-enforced; --ack-vlm required)
# ---------------------------------------------------------------------------
phase6(){
  banner "PHASE 6 — interpretation + VLM + ws3d (7b_v2 anchor)"
  if [ -s "$GATES/WSF_HALT.json" ]; then
    die "WSF_HALT.json present (G1/G4/G5 fail or unscorable gate) — interpretation is MACHINE-BLOCKED (D15). Run the attribution probes; only a decision_table re-run that no longer halts lifts this."
  fi
  if [ "$DRY" = 1 ]; then
    say "PLAN  requires: --ack-vlm flag, $GATES/PHASE4_GO.ok ($(stat_of "$GATES/PHASE4_GO.ok")), no WSF_HALT.json"
    say "PLAN  requires: $HUB/axes_nuisance_screen.json verdict != ALARM ($(stat_of "$HUB/axes_nuisance_screen.json")) — the phase-2 G4-end pre-VLM checkpoint"
    say "PLAN  checks:   Leg-C certification marker $HUB/legc/LEGC_PROBE_BATTERY_CERTIFIED.marker ($(stat_of "$HUB/legc/LEGC_PROBE_BATTERY_CERTIFIED.marker")) — warn-only (legc tooling hard-refuses in-code)"
    say "PLAN  \$ bash _run_vlm_v2.sh   (stops itself at its two HUMAN QC gates; vlm_gemma4 env inside)"
    say "PLAN  \$ bash _run_ws3d_v2.sh  (after v2 pole_terms.json exists)"
    say "PLAN  [WSF_RUN_TIER2=${WSF_RUN_TIER2:-0}] Tier-2/3 interrogation tail: sae fit -> ivica fit -> topology summary (7b_v2 anchor; default OFF)"
    say "PLAN  [WSF_RUN_TEXTBRIDGE=${WSF_RUN_TEXTBRIDGE:-0}] textbridge fit  [caption cache: $(stat_of "g:$HUB/vlm_characterization/image_captions_*.json")]"
    say "PLAN  [WSF_RUN_GROUNDING=${WSF_RUN_GROUNDING:-0}] Tier-3 grounding block: labes_perception (sidecars, no external data) -> inventories [manifest: $(stat_of "$GROUND_DATA/inventories/fetch_manifest.json")] + photo_density [manifest: $(stat_of "$GROUND_DATA/photo_density/fetch_manifest.json")] + transfer_probes [manifest: $(stat_of "$GROUND_DATA/scenicornot/fetch_manifest.json")] — manifest-absent proxies skip+warn"
    return 0
  fi
  [ "$ACK_VLM" = 1 ] || { banner "PHASE 6 requires an explicit --ack-vlm (VLM/ws3d are the last, most expensive, human-gated stages). Stopping."; exit 0; }
  [ -f "$GATES/PHASE4_GO.ok" ] || die "PHASE4_GO.ok missing — pass the phase-3 gate checkpoint with --ack-gates first"

  # PRE-VLM NUISANCE CHECKPOINT (phase-2 G4-end screen; LAUNCH_PLAN wiring
  # item 4): an ALARM (any axis joint R^2 > 0.5 vs pure-capture factors)
  # BLOCKS the VLM spend — naming capture-dominated axes would repeat the F10
  # contamination. Geometry results are untouched by this block.
  need "$HUB/axes_nuisance_screen.json" "phase-2 axes nuisance screen (pre-VLM checkpoint)"
  local nsv
  nsv=$("$PY_BAUK" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" \
        "$HUB/axes_nuisance_screen.json" 2>/dev/null || echo UNREADABLE)
  [ "$nsv" = PASS ] || die "axes nuisance screen verdict is '$nsv' (need PASS) — VLM spend is blocked (clean/re-derive the axes, re-run p2.nuisance_screen). Report: $HUB/axes_nuisance_screen.json"
  say "axes nuisance screen: PASS — VLM spend unblocked."
  # Leg-C certification surface (consumed by the language phase): warn-only —
  # legc_vocab_probes hard-refuses in-code without its marker, so a missing
  # marker here means the Leg-C lane hasn't certified yet, not a launch error.
  [ -s "$HUB/legc/LEGC_PROBE_BATTERY_CERTIFIED.marker" ] \
    || warn "Leg-C certification marker missing ($HUB/legc/LEGC_PROBE_BATTERY_CERTIFIED.marker) — legc fit/evaluate/apply will refuse until 'legc_vocab_probes certify' passes"

  pin_gpu 5090   # VLM 12B loads are 5090-only (LAUNCH_PLAN Phase L)
  local rc=0
  /usr/bin/bash "$PIPE/_run_vlm_v2.sh" || rc=$?
  if [ $rc -ne 0 ]; then
    banner "VLM driver exited rc=$rc — most likely one of its HUMAN gates (QC seed pick / QC_APPROVED pin). See vlm_v2 logs; complete the human step and relaunch phase 6."
    post ":raised_hand: wsf-v2 phase 6 paused at a human gate (vlm driver rc=$rc)."
    exit 2
  fi
  need "$HUB/vlm_characterization/pole_terms.json" "v2 pole_terms (VLM chain terminal)"
  rc=0
  /usr/bin/bash "$PIPE/_run_ws3d_v2.sh" || rc=$?
  [ $rc -eq 0 ] || die "ws3d sub-driver failed rc=$rc"
  need "$HUB/ws3d/ws3d_causal.json" "v2 ws3d causal verdicts"

  # ---- optional Tier-2/3 interrogation tail (INTERROGATION_METHODS Tier-2/3) ----
  # These modules LEARN a vocabulary/factorization and are TRAIN-ON-V2-gated
  # internally (they refuse v1 variants). Strictly sequential, artifact-gated,
  # 7b_v2 anchor, one GPU job at a time. Default OFF (heavy: SAE/ivica train on
  # the mmap + full-corpus encodes).
  local ENV7=( env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 )
  if [ "${WSF_RUN_TIER2:-0}" = 1 ]; then
    step "p6.interro.sae" "g:$HUB/interrogation/sae_${TAG[7b_v2]}_m*_k*_summary.json" 1 \
      "${ENV7[@]}" "$PY_BAUK" -m interrogation.sae fit --variant 7b_v2 --tag "${TAG[7b_v2]}"
    step "p6.interro.ivica" "g:$HUB/interrogation/ivica*_${TAG[7b_v2]}_summary.json" 1 \
      "${ENV7[@]}" "$PY_BAUK" -m interrogation.ivica fit --variant 7b_v2 --tag "${TAG[7b_v2]}"
    step "p6.interro.topology" "g:$HUB/interrogation/topology_${TAG[7b_v2]}_l*_summary.json" 0 \
      "${ENV7[@]}" "$PY_BAUK" -m interrogation.topology summary --variant 7b_v2 --tag "${TAG[7b_v2]}"
  else
    say "SKIP  p6 Tier-2/3 interrogation tail (WSF_RUN_TIER2=1 to enable)"
  fi
  if [ "${WSF_RUN_TEXTBRIDGE:-0}" = 1 ]; then
    if have "g:$HUB/vlm_characterization/image_captions_*.json"; then
      step "p6.interro.textbridge" "g:$HUB/interrogation/textbridge_${TAG[7b_v2]}_summary.json" 1 \
        "${ENV7[@]}" "$PY_BAUK" -m interrogation.textbridge fit --variant 7b_v2 --tag "${TAG[7b_v2]}"
    else
      warn "WSF_RUN_TEXTBRIDGE=1 but the v2 caption cache is absent ($HUB/vlm_characterization/image_captions_*.json) — textbridge skipped (it trains on those captions)"
    fi
  fi

  # ---- optional Tier-3 grounding block (human-perception proxy validation) ----
  # THE CONSTRUCT: interim proxies validating that the embedding space measures
  # human landscape perception/attention (STL-39 is the existing expert proxy;
  # the real lab/field experiments are future work). labes_perception needs no
  # external data (survey-perception sidecars); inventories (BLN/ISOS
  # designation), photo_density (revealed behavior) and transfer_probes
  # (ScenicOrNot/PlacePulse crowdsourced-aesthetics transfer) are each gated on
  # their fetched-data manifest — the acquisition/embedding lanes are written
  # but DATA-GATED, so an absent manifest is a skip+warn, never a failure.
  # All CPU; strictly sequential; 7b_v2 anchor. Default OFF.
  if [ "${WSF_RUN_GROUNDING:-0}" = 1 ]; then
    step "p6.ground.labes_perception" "g:$HUB/grounding/labes_perception*" 0 \
      "${ENV7[@]}" "$PY_BAUK" -m grounding.labes_perception --variant 7b_v2
    local gk
    for gk in inventories photo_density; do
      if have "$GROUND_DATA/$gk/fetch_manifest.json"; then
        step "p6.ground.$gk" "g:$HUB/grounding/${gk}*" 0 \
          "${ENV7[@]}" "$PY_BAUK" -m "grounding.$gk" --variant 7b_v2
      else
        warn "grounding/$gk skipped — fetched-data manifest absent ($GROUND_DATA/$gk/fetch_manifest.json; acquisition script written, data-gated)"
      fi
    done
    if have "$GROUND_DATA/scenicornot/fetch_manifest.json"; then
      step "p6.ground.transfer_probes" "$HUB/grounding/transfer_probes_scenicornot_report.json" 0 \
        "${ENV7[@]}" "$PY_BAUK" -m grounding.transfer_probes run --variant 7b_v2 \
          --dataset scenicornot
    else
      warn "grounding/transfer_probes skipped — fetched-data manifest absent ($GROUND_DATA/scenicornot/fetch_manifest.json; the ScenicOrNot acquisition + byte-identical embed lane is data-gated GPU work, never auto-run)"
    fi
  else
    say "SKIP  p6 Tier-3 grounding block (WSF_RUN_GROUNDING=1 to enable)"
  fi
  say "PHASE 6 complete."
}

# ---------------------------------------------------------------------------
# Phase 7 — G6 harvest, gate re-score, final decision table, readiness report
# ---------------------------------------------------------------------------
phase7(){
  banner "PHASE 7 — final: G6 harvest -> gate re-score -> decision table -> readiness report"
  local ENV7=( env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 )

  # 7.1 harvest the G6 verdict from the phase-3 population reports
  if [ "$DRY" = 1 ]; then
    say "PLAN  p7.g6_harvest -> $GATES/g6_verdict.json (from $SYNTH_ROOT/g6_7b_v2_*/clusterability_report_manifoldnull.json)"
  else
    "$PY_BAUK" - "$SYNTH_ROOT" "$GATES/g6_verdict.json" "$MS" <<'PY' \
      || die "G6 harvest failed (are the phase-3 population runs complete?)"
import glob, json, os, sys
root, out, ms = sys.argv[1:4]
pops = {}
for rp in sorted(glob.glob(os.path.join(root, "g6_*_dev_*", "clusterability_report_manifoldnull.json"))):
    name = os.path.basename(os.path.dirname(rp))          # g6_<variant>_<pop>_dev_<arm>
    body = name[3:]
    r = json.load(open(rp))
    gap = r.get("gap") or r.get("density_mode_persistence") or {}
    n_modes = gap.get("n_persistent_modes", r.get("n_persistent_modes"))
    if n_modes is None:
        raise SystemExit(f"{rp}: no n_persistent_modes field — not the certified V2 readout?")
    key = body.replace("_dev_", "_")                       # <variant>_<pop>_<arm>
    pops[key] = {"n_persistent_modes": int(n_modes), "report": rp}
req = ["7b_v2_m1_pooled_deduped", "7b_v2_within_corrected_google_deduped",
       "7b_v2_within_corrected_apple_deduped"]
missing = [k for k in req if k not in pops]
if missing:
    raise SystemExit(f"G6 not deliverable — required deduped populations missing: {missing}")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"milestone": ms, "populations": pops}, open(out, "w"), indent=2)
print(f"g6_verdict.json written: {len(pops)} population report(s)")
PY
  fi

  # 7.2 gate re-score (cheap; same registered scorer, now with everything on disk)
  if [ "$DRY" = 1 ]; then say "PLAN  p7.rescore + p7.decision_table (+ --amendments-attested if flagged)"
  else
    local rc=0
    $NI "${ENV7[@]}" "$PY_BAUK" -m v2_gates.score_gates score --variant 7b_v2 \
      --milestone "$MS" --holdout exclude --holdout-json "$HOLDOUT" \
      >>"$LOGDIR/p7.rescore.log" 2>&1 || rc=$?
    [ $rc -eq 0 ] || die "gate re-score failed rc=$rc"
    local amend=()
    [ "$AMEND_ATTEST" = 1 ] && amend=( --amendments-attested )
    rc=0
    "${ENV7[@]}" "$PY_BAUK" -m v2_gates.decision_table \
      --gates-report "$GATES/gates_report_${MS}_exclude.json" \
      --g6-verdict "$GATES/g6_verdict.json" \
      --g7-report "$GATES/o3b_paired_arms.json" \
      --variant 7b_v2 "${amend[@]}" \
      >>"$LOGDIR/p7.decision_table.log" 2>&1 || rc=$?
    if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then die "final decision_table crashed rc=$rc"; fi
    say "final decision table emitted (rc=$rc$( [ $rc -eq 3 ] && echo ' — HALT' ))"
  fi

  # 7.3 readiness report (artifact inventory + the decision table, verbatim)
  local RPT=$HUB/reports/wsf_readiness_report_${MS}.md
  if [ "$DRY" = 1 ]; then say "PLAN  p7.report -> $RPT"; return 0; fi
  mkdir -p "$HUB/reports"
  { echo "# WS-F v2 readiness report — $MS ($(date '+%F %T'))"
    echo
    echo "Driver: _run_wsf_v2.sh | milestone $MS | dirs: ${O[7b_v2]} / ${O[aim_v2]} / ${O[vjepa2_v2]}"
    echo "AIM-7B is a deliberately-weaker ONE-DIRECTIONAL robustness control (PREREG_AMENDMENTS #4):"
    echo "its readings falsify, they never confirm."
    echo
    echo "## Artifact inventory"; echo
    local v a
    for v in "${VARIANTS[@]}"; do
      echo "### $v (${TAG[$v]})${LBL[$v]}"
      for a in "manifest.parquet" "V2_ALIGNMENT_ATTESTED.marker" "embeddings_normed.mmap" \
               "cluster_labels_leiden.parquet" "cluster_signatures_summary.parquet" \
               "cluster_nuisance_control.parquet" "cross_paradigm_support.parquet" \
               "cross_method_consensus.parquet" "persistent_homology_${TAG[$v]}.json" \
               "clusterability_report_manifoldnull.json" "intrinsic_dim_crosscheck_${TAG[$v]}.json" \
               "tooling_sensitivity_${TAG[$v]}.json" "id_extra_${TAG[$v]}.json"; do
        printf -- "- %-46s %s\n" "$a" "$(stat_of "${O[$v]}/$a")"
      done
      echo
    done
    echo "### hub (7b_v2) gates + cross-backbone"
    for a in "cross_variant_alignment.parquet" "dedup/selector_report.json" \
             "gates/gates_report_${MS}_exclude.json" "gates/o2b_spatial_null.json" \
             "gates/o3b_id_protocol.json" "gates/o3b_paired_arms.json" \
             "gates/g6_verdict.json" "gates/decision_table.json"; do
      printf -- "- %-46s %s\n" "$a" "$(stat_of "$HUB/$a")"
    done
    printf -- "- %-46s %s\n" "gates/WSF_HALT.json (must be absent)" \
      "$( [ -s "$GATES/WSF_HALT.json" ] && echo 'PRESENT — HALTED' || echo 'absent (good)')"
    echo
    echo "## Decision table"; echo
    cat "$GATES/decision_table.md" 2>/dev/null || echo "(decision_table.md missing)"
  } > "$RPT"
  need "$RPT" "readiness report"
  say "readiness report -> $RPT"
  post ":checkered_flag: wsf-v2 $MS phase 7 complete — readiness report at $RPT"
  say "PHASE 7 complete."
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
banner "WS-F v2 ORCHESTRATOR — milestone $MS$( [ "$DRY" = 1 ] && echo ' [DRY-RUN]' )$( [ -n "$ONLY_PHASE" ] && echo " [phase $ONLY_PHASE only]" )"
say "flags: ack-gates='${ACK_GATES:-}' ack-vlm=$ACK_VLM amendments-attested=$AMEND_ATTEST"
say "envs: baukultur_vpr=$PY_BAUK | rapids_umap=$PY_RAPIDS (s06/GPU-MST only) | vlm_gemma4=$PY_VLM"
say "gpus: 5090=${GPU_5090:-ABSENT} | 4090=${GPU_4090:-ABSENT (partner lanes fall back to the 5090 — sequential single-GPU mode)}"

if [ -n "$ONLY_PHASE" ]; then
  case "$ONLY_PHASE" in
    0|1|2|3|4|5|6|7) "phase$ONLY_PHASE" ;;
    *) die "--phase must be 0..7" ;;
  esac
else
  phase0; phase1; phase2; phase3; phase4; phase5; phase6; phase7
fi
banner "wsf-v2 run finished$( [ "$DRY" = 1 ] && echo ' (dry-run — nothing executed)' )."
