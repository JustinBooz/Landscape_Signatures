#!/bin/bash
# =============================================================================
# DRAFT — v2 VLM calibration pilot driver (VLM_REFRESH_PLAN.md §5 items 1-3).
# =============================================================================
# ***** DO NOT LAUNCH. This is a prepared draft (2026-08-07). *****
# Launch requires: (a) the registry patch applied + revision TODOs filled
# (v2/_pilot_prep/registry_patch.md), (b) the three FRESH helper scripts written
# (see "REUSE vs FRESH" below), (c) resolution of NOTES.md B1 (no v2 caption-set
# frames exist yet), (d) an explicit user OK + a GPU window (never auto-launch —
# v2 lanes may own the cards), (e) PILOT_ACK=yes in the unit environment.
#
# Launch pattern (when authorized) — long jobs need systemd-run --user:
#   systemd-run --user --unit=vlm-pilot \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     -p ManagedOOMPreference=avoid \
#     --setenv=PILOT_ACK=yes \
#     /usr/bin/bash /home/jubooz/landscape_signatures/v2/_pilot_prep/pilot_driver_draft.sh
#
# Protocol: strict-sequential, artifact-gated stages (never bare markers), ONE
# model resident at a time — each GPU stage is one python process that loads
# exactly one model and exits (fresh CUDA context per model, the v1 abort+resume
# resilience pattern). 5090 only: CUDA_VISIBLE_DEVICES=0. env vlm_gemma4 for
# anything that loads a VLM; baukultur_vpr for CPU analysis. HF_HUB_OFFLINE=1
# (plan §4: a mid-run upstream repo edit must not change the instrument).
#
# Stages (delete a stage's artifact to redo):
#   [0] preflight (CPU): ack + helper-script existence + registry/pin checks +
#       py_compile + gemma-4-12B config transformers_version check + probe-set build
#   [1] per-model probes (GPU, sequential): parse-contract / ILLEGIBLE-contract /
#       thought-strip / garbage-token / bf16+peak-VRAM / token-budget probes
#       -> outputs_v2_7b/vlm_pilot/probe_report_<model>.json  (plan §5.1, §7)
#   [2] paired pilot (GPU, sequential): the SAME 400 caption-set frames captioned
#       by gemma4-e4b AND gemma4-12b AND qwen3.5
#       -> outputs_v2_7b/vlm_pilot/captions_<model>.json      (plan §5.2)
#   [3] agreement re-baseline (CPU): cross-model agreement + length/vocab drift +
#       lens-term rates -> agreement_baseline.json + pilot_report.md (plan §5.3)
#       The go/no-go (§7) is a HUMAN read of pilot_report.md — this driver only
#       measures and records (characterize, don't gate).
#
# -----------------------------------------------------------------------------
# REUSE vs FRESH
# -----------------------------------------------------------------------------
# REUSED (existing, unmodified — called as-is or imported as a library):
#   * caption_archetypes.py (post-registry-patch): MODELS registry + load_model()
#     (one-model-at-a-time adapter incl. sdpa fallback + revision/dtype/processor
#     kwargs), center_crop_518() (the 518 consistency contract),
#     CAPTION_PROMPT / SYNTH_PROMPT / CONTRAST_PROMPT / AGREE_PROMPT,
#     Adapter.text() for the text-only parse probes, and the stage-A verdict
#     machinery _bank_caption()/caption_status()/_is_done() (ILLEGIBLE
#     confirmation flow, garbage x3 bound, CUDA-fault abort semantics).
#   * qc_archetype_images.py cmd_selftest (lines ~993-1055): the certified
#     synthetic probe-image RECIPES (magenta glitch, composite, black junk;
#     whiteout / textured-dark-forest / green-scene guards). The generators are
#     inline in cmd_selftest, so vlm_pilot_probes.py replicates the recipes
#     (cited by line) rather than importing them.
#   * pole_terms.py: caption_terms() + LENS_VOCAB + LENS_RATE for the §5.2
#     lens-term-rate re-check on the new model's phrasing.
#   * _run_vlm_v2.sh: this driver's skeleton (mark/step/die/gpu_free_wait,
#     /usr/bin/grep pinning, webhook post) is copied from it.
#   * interp_common anchor routing: everything runs LANDSCAPE_VARIANT=7b_v2, so
#     all writes land in outputs_v2_7b/ (v1 dirs are write-refused by contract).
# FRESH:
#   * graph_pipeline/vlm_pilot_probes.py   — WRITTEN 2026-08-07 (registry patch
#     applied the same day; stage [1] is launchable once probes are built)
#   * graph_pipeline/vlm_pilot_caption.py  (make-frames + caption --model X) — TODO
#   * graph_pipeline/vlm_pilot_agreement.py — TODO
#   Specs for the TODO two are in the stage comments below + NOTES.md.
# -----------------------------------------------------------------------------
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
OUT=$PIPE/outputs_v2_7b
PILOT=$OUT/vlm_characterization/pilot      # canonical pilot dir (coordinator 2026-08-07);
                                           # inside outputs_v2_* -> passes assert_v2_write_dir
LOGDIR=$REPO/v2_data/logs                  # per task: logs under v2_data/logs/
cd "$PIPE" || exit 1

export PYTHONUNBUFFERED=1
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096
export CUDA_DEVICE_ORDER=PCI_BUS_ID       # REQUIRED: default order is FASTEST_FIRST, which put
                                           # the 4090 at CUDA index 0 in the first probe run
export CUDA_VISIBLE_DEVICES=0              # with PCI_BUS_ID order: index 0 == nvidia-smi 0 ==
                                           # the RTX 5090 @ PCI 02:00.0 (32 GB; the 12B needs it)
export HF_HUB_OFFLINE=1                    # plan §4: instrument frozen after prefetch
export VLM_BATCH=${VLM_BATCH:-8}
export TOKENIZERS_PARALLELISM=false

PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
GREP=/usr/bin/grep                         # profile aliases grep->ugrep (empty-input -q/-c differ)
THREADS="OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6"

# probe roster = both Gemma legs + the Qwen consensus partner. molmo2-o (third
# leg) can be appended via PILOT_MODELS once its probe behavior is of interest.
PILOT_MODELS=${PILOT_MODELS:-"gemma4-e4b gemma4-12b qwen3.5"}
PILOT_N=${PILOT_N:-400}                    # §5.2: ~300-500; 400 chosen
PILOT_SEED=${PILOT_SEED:-0}

MAIN=$LOGDIR/vlm_pilot_driver.log
mkdir -p "$LOGDIR" "$PILOT"
WEBHOOK_URL=$($GREP -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")

mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1
  return 0; }
die(){ mark "FATAL: $1"; post ":x: vlm-pilot ABORTED at: $1"; exit 1; }
step(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $LOGDIR/$lf"
  "$@" >"$LOGDIR/$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }
# json PASS gate helper (artifact-gated, never bare markers / bare grep -q)
jget(){ "$PY_BAUK" - "$1" "$2" <<'PY'
import json, sys
try:
    v = json.load(open(sys.argv[1]))
    for k in sys.argv[2].split("."):
        v = v[k]
    print(v)
except Exception:
    print("MISSING")
PY
}
gpu_free_wait(){ local w=0 ok=0 napps aout arc
  while true; do
    aout=$(/usr/bin/nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null); arc=$?
    if [ $arc -eq 0 ]; then napps=$(printf '%s\n' "$aout" | $GREP -vi gnome-remote-desktop | $GREP -c '[^[:space:]]')
    else napps="err"; fi
    if [ "$napps" = "0" ]; then ok=$((ok+1)); [ $ok -ge 2 ] && return 0
    else ok=0; fi
    [ $((w % 600)) -eq 0 ] && mark "  waiting for a free 5090 (apps=$napps)"
    sleep 60; w=$((w+60)); done; }

mark "================ VLM PILOT DRIVER (DRAFT) (PID $$) ================"

# ---- [0] preflight (CPU only) ----------------------------------------------
[ "${PILOT_ACK:-}" = "yes" ] || die "PILOT_ACK!=yes — this is a DRAFT; explicit user OK + ack env required"

# FRESH helper scripts must exist (they are specs only until written):
for f in vlm_pilot_probes.py vlm_pilot_caption.py vlm_pilot_agreement.py; do
  [ -s "$PIPE/$f" ] || die "$f missing — FRESH script not yet written (see driver header + NOTES.md)"
done

# registry state: gemma4-12b present, revision pins filled for every pilot model
# (compile-only import: caption_archetypes lazy-loads models, no GPU touched).
step "preflight_registry" vlm_pilot_00_registry.log env CUDA_VISIBLE_DEVICES="" \
  "$PY_VLM" - <<PY || die "registry preflight (apply registry_patch.md + fill revision TODOs)"
import os, sys
os.environ["LANDSCAPE_VARIANT"] = "7b_v2"
sys.path.insert(0, "$PIPE")
import caption_archetypes as CA
need = "${PILOT_MODELS}".split()
missing = [m for m in need if m not in CA.MODELS]
assert not missing, f"not in MODELS registry: {missing}"
unpinned = [m for m in need if not CA.MODELS[m].get("revision")]
assert not unpinned, (f"revision pin is None/TODO for {unpinned} — fill from "
                      f"v2_data/logs/vlm_prefetch.log / hub cache refs (registry_patch.md)")
spec = CA.MODELS["gemma4-12b"]
assert spec.get("torch_dtype") == "bfloat16", "12B must pin bf16 (fp16 overflow class)"
assert (spec.get("processor_kwargs") or {}).get("max_soft_tokens") == 560, \
    "12B must pin max_soft_tokens=560 (the verified budget kwarg; " \
    "visual_token_budget was silently swallowed)"
assert spec.get("strip_thought_tags"), "12B must enable thought-tag stripping"
print("registry preflight OK:", {m: CA.MODELS[m]["revision"] for m in need})
PY

step "preflight_compile" vlm_pilot_00_compile.log env CUDA_VISIBLE_DEVICES="" bash -c \
  "$PY_VLM -m py_compile caption_archetypes.py vlm_pilot_probes.py vlm_pilot_caption.py &&
   $PY_BAUK -m py_compile vlm_pilot_agreement.py" || die "py_compile"

# §7: cached gemma-4-12B config.json must not demand transformers > 5.10.2
step "preflight_tfver" vlm_pilot_00_tfver.log env CUDA_VISIBLE_DEVICES="" \
  "$PY_VLM" - <<'PY' || die "gemma-4-12B transformers_version gate (env-bump decision needed, plan §3)"
import glob, json
from packaging.version import Version
import transformers
snaps = glob.glob("/home/jubooz/.cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/*/config.json")
assert snaps, "gemma-4-12B not in the hub cache — run the prefetch (plan §4) first"
declared = json.load(open(snaps[0])).get("transformers_version", "0")
have = transformers.__version__
print(f"declared {declared} vs installed {have}")
assert Version(declared) <= Version(have), f"config demands transformers {declared} > installed {have}"
PY

# probe set build (CPU; FRESH vlm_pilot_probes.py `make-probes`):
#   - regenerates the six certified synthetic probes from qc_archetype_images.py
#     cmd_selftest recipes (glitch/composite/black must yield ILLEGIBLE; whiteout/
#     dark-forest/green guards must NOT — plan §5.1a)
#   - adds real glitch-probe frames (the fp16-overflow class, §1.1) and guard
#     frames IF a v2 QC cache exists; degrades to synthetic-only with a WARN
#     (NOTES.md B3)
#   -> $PILOT/probes/*.png + $PILOT/probes/probe_set.json (per-probe expectation)
if [ -s "$PILOT/probes/probe_set.json" ]; then
  mark "[0] probe set present — skip"
else
  step "make_probes" vlm_pilot_00_probes.log env CUDA_VISIBLE_DEVICES="" $THREADS \
    "$PY_BAUK" vlm_pilot_probes.py make-probes --out "$PILOT/probes" || die "make-probes"
  [ -s "$PILOT/probes/probe_set.json" ] || die "probe-set gate"
fi

# ---- [1] per-model probes (GPU; ONE model per process) -----------------------
# FRESH vlm_pilot_probes.py `run --model X` (imports caption_archetypes as a
# library: load_model, center_crop_518, CAPTION_PROMPT, prompts, Adapter.text):
#   a) ILLEGIBLE contract (semantics corrected 2026-08-07): exact-'ILLEGIBLE'
#      binds on black_noise + REAL junk frames; the not-ILLEGIBLE guard half
#      binds on green_scene_guard + REAL guard frames (--extra-dir); the other
#      synthetic stat-fields are stress-only — a VLM correctly describes clean
#      color fields and calls featureless noise ILLEGIBLE (plan §5.1a)
#   b) parse contracts (§5.1b): text-only SYNTH/CONTRAST/AGREE calls on dummy
#      caption lists -> last-line format must yield 'CONVERGENCE:', 'AXIS NAME:',
#      'CONFIDENCE:', 'AGREEMENT:' (webapp/prepare_data.py:1575 parses AXIS NAME
#      — a real downstream consumer)
#   c) thought/thinking suppression (§5.1c): re-decode one caption with
#      skip_special_tokens=False, record the RAW channel-tag grammar, assert the
#      post-strip text has no '<|' residue (12B) / no task-restatement preamble
#      (Qwen; _clean_caption + enable_thinking=False re-probed)
#   d) garbage tokens on glitch probes (§5.1d): no '<unused', no token-loop
#      degeneracy (reuses caption_archetypes._is_garbage)
#   e) §7 hardware gates: model dtype is bf16 end-to-end; single-image forward
#      peak via torch.cuda.max_memory_allocated < 30 GB; effective image-token
#      count in one encoding ≈ 560 for gemma4-12b (verifies the processor-kwarg
#      NAME actually took — NOTES.md C1)
#   f) (optional, --with-region-probe) one red-box REGION_PROMPT probe — an early
#      read on §8's open question (encoder-free 12B box compliance); the real
#      stage-B re-probe stays at campaign stage [11]
#   -> $PILOT/probe_report_<model>.json  {"verdict": "PASS"|"FAIL", per-check detail}
for M in $PILOT_MODELS; do
  RPT=$PILOT/probe_report_$M.json
  if [ "$(jget "$RPT" verdict)" = "PASS" ]; then
    mark "[1] probes $M already PASS — skip"; continue
  fi
  gpu_free_wait
  step "probes_$M" "vlm_pilot_01_probes_$M.log" \
    "$PY_VLM" vlm_pilot_probes.py run --model "$M" --probes "$PILOT/probes" \
      --out "$RPT" --with-region-probe || die "probe run $M"
  [ "$(jget "$RPT" verdict)" = "PASS" ] || die "probe gate $M FAILED — read $RPT (fallback: plan §7 last item)"
done
post ":microscope: vlm-pilot stage 1 probes PASS for: $PILOT_MODELS"

# ---- [2] paired pilot captions (GPU; same frames, every model) ---------------
# FRESH vlm_pilot_caption.py:
#   `make-frames`: sample PILOT_N gids from the v2 caption_set
#     (outputs_v2_7b/archetype_samples.parquet[caption_set] + archetype_images/),
#     stratified over part kinds, seeded -> $PILOT/pilot_frames.json (fixed list;
#     written ONCE so every model captions IDENTICAL frames).
#     HARD PRECONDITION (NOTES.md B1): the v2 caption set exists only after
#     _run_vlm_v2.sh stages [5]-[9] (themselves behind PHASE4_GO + QC gates).
#     No silent v1 fallback — an explicit reviewed override
#     (PILOT_FRAMES_PARQUET=<path>) is the only alternative frame source.
#   `caption --model X`: imports caption_archetypes as a library; the IDENTICAL
#     protocol (center_crop_518 + CAPTION_PROMPT + greedy decode + the
#     _bank_caption/caption_status verdict flow incl. CUDA-fault abort) but
#     banked to $PILOT/captions_<model>.json — deliberately ISOLATED from the
#     campaign caches image_captions_<model>.json (a pilot must not pre-seed the
#     instrument-of-record cache before the GO decision; NOTES.md C4).
if [ ! -s "$PILOT/pilot_frames.json" ]; then
  [ -s "$OUT/archetype_samples.parquet" ] || die \
    "no v2 archetype_samples.parquet — the v2 caption set does not exist yet (NOTES.md B1: run _run_vlm_v2.sh [5]-[9] first, or set PILOT_FRAMES_PARQUET explicitly)"
  step "make_frames" vlm_pilot_02_frames.log env CUDA_VISIBLE_DEVICES="" $THREADS \
    "$PY_BAUK" vlm_pilot_caption.py make-frames --n "$PILOT_N" --seed "$PILOT_SEED" \
      --out "$PILOT/pilot_frames.json" ${PILOT_FRAMES_PARQUET:+--samples "$PILOT_FRAMES_PARQUET"} \
    || die "make-frames"
fi
for M in $PILOT_MODELS; do
  CAPS=$PILOT/captions_$M.json
  if [ "$(jget "$CAPS" done.complete)" = "True" ]; then
    mark "[2] captions $M complete — skip"; continue
  fi
  gpu_free_wait
  # resumable: the stage-A skip-if-done semantics carry over via caption_status
  step "caption_$M" "vlm_pilot_02_caption_$M.log" \
    "$PY_VLM" vlm_pilot_caption.py caption --model "$M" \
      --frames "$PILOT/pilot_frames.json" --out "$CAPS" || die "pilot caption $M"
  [ "$(jget "$CAPS" done.complete)" = "True" ] || die "caption completeness gate $M"
done
post ":speech_balloon: vlm-pilot stage 2 captions done ($PILOT_N frames x $PILOT_MODELS)"

# ---- [3] agreement re-baseline (CPU) ----------------------------------------
# FRESH vlm_pilot_agreement.py (baukultur_vpr; no GPU):
#   per-frame, per model pair (gemma4-12b|qwen3.5 = the v2 instrument read;
#   gemma4-e4b|qwen3.5 = the v1-configuration reference; gemma4-e4b|gemma4-12b
#   = the swap drift read, §5.2):
#     - caption-embedding cosine (MiniLM mean-pool, the pole_terms.py:200
#       machinery pattern) + content-term Jaccard (pole_terms.caption_terms)
#     - length + vocabulary drift distributions (§5.2)
#     - lens-term mention rate per model (pole_terms.LENS_VOCAB / LENS_RATE —
#       the stoplist was tuned on v1 phrasing; §5.2 re-check)
#     - ILLEGIBLE / garbage_persistent rates per model + concordance
#   -> $PILOT/agreement_baseline.json  (the v2 BASELINE — recorded as
#      instrument-specific; explicitly NOT comparable to the v1 "0.430" figure,
#      which is a cross-BACKBONE region-saliency number — NOTES.md C3)
#   -> $PILOT/pilot_report.md          (the human go/no-go artifact, §7:
#      "pilot agreement >= sanity floor vs gemma4-e4b"; a collapse on clean
#      frames = artifact alarm per the F10 lesson, not a "models improved" story)
step "agreement" vlm_pilot_03_agreement.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  "$PY_BAUK" vlm_pilot_agreement.py --pilot-dir "$PILOT" \
    --models $PILOT_MODELS || die "agreement baseline"
[ -s "$PILOT/agreement_baseline.json" ] || die "agreement artifact gate"
[ -s "$PILOT/pilot_report.md" ] || die "pilot report gate"

date '+%F %T' > "$PILOT/PILOT_MEASURED.marker"   # measured, NOT approved —
# the GO/NO-GO (12B swap vs e4b fallback, plan §5.2/§7) is a human decision on
# pilot_report.md; record it in v2/VLM_REFRESH_PLAN.md + flip _run_vlm_v2.sh
# [10]/[11] --models + pole_terms.py MODELS only on GO.
mark "================ VLM PILOT COMPLETE (verdict = human read of pilot_report.md) ================"
post ":bar_chart: vlm-pilot measured — review outputs_v2_7b/vlm_pilot/pilot_report.md for the §7 go/no-go."
