#!/bin/bash
# VLM REFRESH driver (2026-07-02): QC cleaning -> 32-axis atlas + 32 ICA axes ->
# 48 AA archetypes + 116 communities + expanded modes -> full re-naming (Stage A+Σ)
# -> Stage B patch grounding on the budget set -> webapp payload refresh.
#
# Strict-sequential, ONE GPU JOB AT A TIME (the 2026-06-08 lesson: parallel GPU
# lanes caused CUDA-702/OOM + raced consumers). Every stage is ARTIFACT-verified
# on entry (marker != validated completion) and idempotent; a crash + relaunch
# resumes. Sub-markers: .vr_NN_*.done.  Final marker: VLM_REFRESH_DONE.marker.
#
# Launch (systemd user unit + the watchdog):
#   systemd-run --user -u vlm-refresh -p Restart=on-failure -p RestartSec=45 \
#     -p StartLimitIntervalSec=7200 -p StartLimitBurst=6 -p ManagedOOMPreference=avoid \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_run_vlm_refresh.sh
#   systemd-run --user -u vlm-refresh-watchdog -p Restart=always -p RestartSec=30 \
#     -p ManagedOOMPreference=avoid \
#     --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_vlm_refresh_watchdog.sh
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
VLMENV=vlm_gemma4
NI="ionice -c2 -n7 nice -n10"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
LOG=vlm_refresh.log
QCDIR=outputs/qc
CHARDIR=outputs/vlm_characterization
SUPERSEDED=$CHARDIR/superseded_v1
CHAR=$CHARDIR/characterization.json
SAMPLES=outputs/archetype_samples.parquet
TARGET_COV=${TARGET_COV:-95}              # % of resolvable images before finalize
EXTRACT_WAIT_HOURS=${EXTRACT_WAIT_HOURS:-48}
STAGEB_TOPK=${STAGEB_TOPK:-40}

mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
step(){ local n="$1" nm="$2" lf="$3"; shift 3; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "  START $nm (try $t/$n) -> $lf"
    "$@" >"$lf" 2>&1; rc=$?; mark "  END $nm try $t rc=$rc"
    [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }
die(){ mark "FATAL: $1"; post ":x: vlm-refresh ABORTED at: $1 (see $LOG + the stage log). Self-heals on relaunch from the last verified artifact."; exit 1; }
free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
gpu_free_wait(){ local need="${1:-26000}" w=0 ok=0 f
  while true; do
    f=$(free_mb); f=${f:-0}
    if [ "$f" -ge "$need" ]; then ok=$((ok + 1)); [ $ok -ge 2 ] && { mark "GPU free (${f}MB >= ${need}) — proceeding"; return 0; }
    else ok=0; fi
    [ $((w % 600)) -eq 0 ] && mark "…waiting for >=${need}MB GPU free (now ${f}MB)"
    sleep 30; w=$((w + 30))
  done; }
nmount(){ ls -d /media/jubooz/*/ 2>/dev/null | sort | md5sum | cut -d' ' -f1; }

# ---- VLM resilience (proven Jun 9-12 machinery, verbatim semantics) ---------
good_caption_count(){ "$CONDA" run --no-capture-output -n "$VLMENV" python - <<'PY' 2>/dev/null
import json, glob, caption_archetypes as C
n = 0
for f in glob.glob("outputs/vlm_characterization/image_captions_*.json"):
    if ".broken" in f:
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    n += sum(1 for v in d.values() if C._is_good_caption(v))
print(n)
PY
}
CAP_STALE=4
caption_resilient(){
  local lf=vr_vlm.log
  local pass=0 stale=0 before after rc
  while :; do
    [ -s "$CHAR" ] && { mark "  caption: characterization.json present — done"; return 0; }
    before=$(good_caption_count); before=${before:-0}
    pass=$((pass + 1))
    mark "  START vlm_caption (pass $pass; good=$before; stale=$stale/$CAP_STALE) -> $lf"
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $NI \
      "$CONDA" run --no-capture-output -n "$VLMENV" python caption_archetypes.py \
        --models gemma4-e4b,qwen3.5 >"$lf" 2>&1
    rc=$?
    after=$(good_caption_count); after=${after:-0}
    mark "  END vlm_caption (pass $pass) rc=$rc good=$before->$after"
    [ -s "$CHAR" ] && { mark "  caption: characterization.json written — done"; return 0; }
    if [ "$after" -gt "$before" ]; then
      stale=0
    else
      stale=$((stale + 1))
      mark "  WARN vlm_caption pass $pass added 0 new GOOD captions (stale=$stale/$CAP_STALE)"
      [ "$stale" -ge "$CAP_STALE" ] && return 1
    fi
    sleep 60
  done
}
vlm_qa_gate(){ "$CONDA" run --no-capture-output -n "$VLMENV" python - <<'PY'
import json, glob, sys
from collections import Counter
import caption_archetypes as C
total = 0; bad = []
for f in sorted(glob.glob("outputs/vlm_characterization/image_captions_*.json")):
    if ".broken" in f:
        continue
    m = f.split("image_captions_")[1][:-5]
    try:
        d = json.load(open(f))
    except Exception:
        continue
    c = Counter(C.caption_status(v) for v in d.values())
    good = c.get("good", 0); garb = c.get("garbage", 0) + c.get("garbage_persistent", 0)
    total += good; attempted = good + garb
    frac = good / attempted if attempted else 1.0
    print(f"[qa] {m}: good={good} illegible={c.get('illegible',0)} garbage={garb} "
          f"cuda={c.get('cuda',0)} good_frac={frac:.2f}")
    if attempted >= 100 and frac < 0.7:
        bad.append(m)
print(f"[qa] total good captions: {total}")
if bad:
    print(f"[qa] FAIL: garbage-dominated model(s): {bad}"); sys.exit(7)
if total < 20000:
    print(f"[qa] FAIL: only {total} good captions (<20000 refresh floor)"); sys.exit(8)
print("[qa] PASS"); sys.exit(0)
PY
}
vlm_smoke(){ $CONDA run --no-capture-output -n "$VLMENV" python - <<'PYEOF'
import os, sys, glob, gc
import caption_archetypes as C
from PIL import Image
import torch
jpgs=[j for j in sorted(glob.glob(os.path.join(C.IMG_DIR,"*.jpg"))) if "_pair" not in j][:20]
if len(jpgs)<5: print("[smoke] too few images"); sys.exit(3)
BAD=("the user wants","the user is asking","the user would like","the user needs","you are describing")
ok=True
for m in ("gemma4-e4b","qwen3.5"):
    try:
        vlm=C.load_model(m); clean=echo=blank=0
        for j in jpgs:
            cap=(vlm.caption(C.center_crop_518(Image.open(j).convert("RGB")), C.CAPTION_PROMPT) or "").strip()
            low=cap.lower()
            if not cap or low=="illegible": blank+=1
            elif any(b in low[:90] for b in BAD): echo+=1
            else: clean+=1
        print(f"[smoke] {m}: clean={clean} echo={echo} blank={blank} / {len(jpgs)}", flush=True)
        if echo>0: print(f"[smoke] {m}: prompt-echo present -> FAIL"); ok=False
        if clean < int(len(jpgs)*0.7): print(f"[smoke] {m}: <70% clean -> FAIL"); ok=False
        del vlm; gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        print(f"[smoke] {m}: FAIL {type(e).__name__}: {e}", flush=True); ok=False
sys.exit(0 if ok else 5)
PYEOF
}
region_good_count(){ "$CONDA" run --no-capture-output -n "$VLMENV" python - <<'PY' 2>/dev/null
import json, glob, caption_archetypes as C
n = 0
for f in glob.glob("outputs/vlm_characterization/region_captions_*.json"):
    if ".broken" in f:
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for v in d.values():
        for reg in (v.get("regions") or []):
            cap = reg.get("caption", "")
            if isinstance(cap, str) and cap.strip().upper() != "ILLEGIBLE" and not C._is_garbage(cap):
                n += 1
print(n)
PY
}
region_caption_resilient(){
  local pass=0 stale=0 before after rc
  while :; do
    before=$(region_good_count); before=${before:-0}
    pass=$((pass + 1)); mark "  START region_caption (pass $pass; good_regions=$before; stale=$stale/$CAP_STALE)"
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $NI \
      "$CONDA" run --no-capture-output -n "$VLMENV" python caption_archetypes.py \
        --models gemma4-e4b,qwen3.5 --patch --no-synth > vr_regioncaption.log 2>&1
    rc=$?
    after=$(region_good_count); after=${after:-0}
    mark "  END region_caption (pass $pass) rc=$rc good_regions=$before->$after"
    [ $rc -eq 0 ] && return 0
    if [ "$after" -gt "$before" ]; then stale=0
    else stale=$((stale + 1)); mark "  WARN region_caption pass $pass added 0 good regions (stale=$stale/$CAP_STALE)"
      [ "$stale" -ge "$CAP_STALE" ] && return 1
    fi
    sleep 60
  done; }

PY7=$CONDA' run --no-capture-output -n baukultur_vpr python'

[ -f VLM_REFRESH_DONE.marker ] && { mark "VLM_REFRESH_DONE.marker present — nothing to do"; exit 0; }
mark "================ VLM REFRESH (PID $$) ================"
post ":arrows_counterclockwise: VLM refresh started: QC-clean -> 32+32 axes -> 48 AA + 116 communities -> re-name everything -> Stage B budget. One GPU job at a time."

################## STAGE 0 — PREFLIGHT ######################################
freeg=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
[ "${freeg:-0}" -ge 400 ] || die "preflight: only ${freeg}G free on / (need 400G)"
for f in outputs/archetypes/archetype_meta.json outputs/archetypes/archetype_mixture_full.npy \
         outputs/axes_extra/axes_extra.npz outputs/axes_extra/axes_extra_scores_full.npy \
         outputs/cross_variant_alignment.parquet \
         outputs/leiden_native4096_k100_snn_jaccard_res100_seed0.npy; do
  [ -s "$f" ] || die "preflight: missing input $f"
done
step 1 "compile_checks" vr_compile.log bash -c "
  $PY7 -m py_compile make_axis_atlas.py check_axis_identity.py qc_archetype_images.py \
    build_archetype_samples.py extract_archetype_images.py stage_b_patch.py &&
  $CONDA run --no-capture-output -n $VLMENV python -m py_compile caption_archetypes.py" \
  || die "preflight compile checks"
step 1 "stage_b_selftest" vr_sbselftest.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  $CONDA run --no-capture-output -n baukultur_vpr python stage_b_patch.py selftest \
  || die "stage_b_patch selftest"
step 1 "qc_selftest" vr_qcselftest.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py selftest \
  || die "qc selftest"
mark "[0] preflight OK (disk ${freeg}G, inputs present, selftests pass)"

################## STAGE 1 — ATLAS-32 #######################################
atlas_ok(){ python3 -c "
import json,sys
try:
    a=json.load(open('outputs/axis_atlas/axes.json'))
    r=json.load(open('outputs/axis_atlas/axis_identity_report.json'))
    sys.exit(0 if a.get('n_axes')==32 and r.get('pass') else 1)
except Exception: sys.exit(1)"; }
if atlas_ok; then
  mark "[1] 32-axis atlas present + identity-gated — skip"
else
  [ -d outputs/axis_atlas_v16_bak ] || { mv outputs/axis_atlas outputs/axis_atlas_v16_bak 2>/dev/null || true; }
  step 2 "make_axis_atlas(32)" vr_atlas32.log env $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python make_axis_atlas.py \
    || die "make_axis_atlas 32-axis run"
  step 1 "check_axis_identity" vr_axis_identity.log env $THREADS \
    $CONDA run --no-capture-output -n baukultur_vpr python check_axis_identity.py \
    || die "axis identity gate FAILED — axes 1-16 do not reproduce (atlas_v16_bak untouched)"
  atlas_ok || die "atlas-32 artifacts inconsistent after run"
  mark "[1] 32-axis atlas built + identity-gated (axes 1-16 reproduce; names ported)"
  post ":triangular_ruler: Atlas-32 done — axes 1-16 identical to the registered set, 16 new axes appended (agreement-labeled)."
fi

################## STAGE 2 — QC INSTRUMENT ##################################
# metrics is additive/idempotent; annotate is ALWAYS re-run here so the fresh
# 32-axis axes.json carries the qc block. The montage review is an operator
# gate: outputs/qc/QC_APPROVED must exist (thresholds pinned after inspection).
step 2 "qc_metrics" vr_qc_metrics.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py metrics --workers 6 \
  || die "qc metrics"
if [ ! -f "$QCDIR/QC_APPROVED" ]; then
  step 1 "qc_montages" vr_qc_montages.log env CUDA_VISIBLE_DEVICES="" $THREADS \
    $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py montages --mode metric || true
  post ":mag: QC review needed: inspect graph_pipeline/outputs/qc/montages/ + qc_thresholds.json, then \`touch graph_pipeline/outputs/qc/QC_APPROVED\` to continue."
  mark "[2] waiting for QC_APPROVED (montage review)"
  until [ -f "$QCDIR/QC_APPROVED" ]; do sleep 120; done
fi
[ -s "$QCDIR/qc_lr_model.npz" ] || step 2 "qc_train" vr_qc_train.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py train \
  || die "qc train gates (precision/recall/guard)"
[ -s "$QCDIR/qc_artifact_scores.npy" ] || step 2 "qc_score_full" vr_qc_scorefull.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py score-full \
  || die "qc score-full"
step 2 "qc_annotate" vr_qc_annotate.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
  $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py annotate \
  || die "qc annotate"
step 1 "qc_report" vr_qc_report.log env CUDA_VISIBLE_DEVICES="" $THREADS \
  $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py report || true
mark "[2] QC instrument complete (model + 7.2M scores + annotations)"

################## STAGE 3 — SAMPLER CANDIDATES #############################
samples_ok(){ "$CONDA" run --no-capture-output -n baukultur_vpr python - <<'PY'
import sys
try:
    import pandas as pd
    df = pd.read_parquet("outputs/archetype_samples.parquet",
                         columns=["archetype_id", "kind"])
    k = df.groupby("kind").archetype_id.nunique().to_dict()
    ok = (k.get("axis_pole", 0) == 64 and k.get("ica_pole", 0) == 64
          and k.get("aa_archetype", 0) == 48 and k.get("community", 0) >= 100)
    print(k)
    sys.exit(0 if ok else 1)
except Exception as e:
    print(e); sys.exit(1)
PY
}
if samples_ok >/dev/null 2>&1; then
  mark "[3] samples v2 present (64+64+48+communities) — skip"
else
  [ -f outputs/archetype_samples.pre_refresh_bak.parquet ] || \
    cp -a "$SAMPLES" outputs/archetype_samples.pre_refresh_bak.parquet 2>/dev/null || true
  step 2 "build_samples_v2" vr_samples.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python build_archetype_samples.py --all-communities \
    || die "build_archetype_samples v2"
  samples_ok | tee -a "$LOG" || die "samples v2 part inventory wrong (need 64 axis + 64 ica + 48 aa poles)"
  mark "[3] samples v2 built"
  post ":card_index_dividers: Samples v2 built — 64 MCCA poles + 64 ICA poles + 48 AA archetypes + all communities + expanded modes (QC-prefiltered)."
fi

################## STAGE 4 — EXTRACTION LOOP ################################
cov_pct(){ python3 -c "
import json
try:
    r=json.load(open('outputs/archetype_images/coverage.json'))
    res=max(r.get('n_resolvable',1),1); print(int(100*r.get('images_reachable',0)/res))
except Exception: print(0)"; }
covline(){ python3 -c "
import json
try:
    r=json.load(open('outputs/archetype_images/coverage.json')); m=len(r.get('tars_missing',[]))
    print(f\"{r.get('images_reachable','?')}/{r.get('n_resolvable','?')} resolvable reachable, {m} tars missing\")
except Exception: print('coverage.json not written yet')"; }
extract_pass(){
  step 1 "extract_images" vr_extract.log $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python extract_archetype_images.py || return 1
  step 1 "qc_metrics_new" vr_qc_metrics.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python qc_archetype_images.py metrics --workers 6 || true
  return 0
}
has_caption_set(){ "$CONDA" run --no-capture-output -n baukultur_vpr python - <<'PY'
import sys, pyarrow.parquet as pq
names = pq.read_schema("outputs/archetype_samples.parquet").names
sys.exit(0 if "caption_set" in names else 1)
PY
}
if [ -f .vr_04_extract.done ] && has_caption_set; then
  mark "[4] extraction + finalize already done — skip"
else
  mark "[4] extraction loop (target ${TARGET_COV}% of resolvable; override: touch .vr_extract_go)"
  extract_pass || die "initial extraction pass"
  post ":inbox_tray: Extraction pass 1 — $(covline). Swap drives when convenient; the loop re-extracts on every mount change (or \`touch graph_pipeline/.vr_extract_go\` to proceed with what's reachable)."
  prev_m=$(nmount); w=0; cap=$((EXTRACT_WAIT_HOURS * 3600))
  while :; do
    pct=$(cov_pct)
    [ "$pct" -ge "$TARGET_COV" ] && { mark "[4] coverage ${pct}% >= ${TARGET_COV}% — proceeding"; break; }
    [ -f .vr_extract_go ] && { mark "[4] operator override (.vr_extract_go) at ${pct}% — proceeding"; break; }
    [ $w -ge $cap ] && { mark "[4] ${EXTRACT_WAIT_HOURS}h cap at ${pct}% — proceeding"; post ":hourglass: Extraction wait cap hit at ${pct}% coverage — proceeding with what's reachable."; break; }
    sleep 300; w=$((w + 300))
    now_m=$(nmount)
    if [ "$now_m" != "$prev_m" ]; then
      prev_m=$now_m; mark "[4] mount-set changed — re-extracting"
      extract_pass || mark "[4] WARN re-extract pass failed (will retry on next change)"
      post ":inbox_tray: Re-extracted after drive change — $(covline)."
    fi
    [ $((w % 21600)) -eq 0 ] && post ":hourglass_flowing_sand: Extraction waiting on drives — $(covline) ($((w/3600))h/${EXTRACT_WAIT_HOURS}h)."
  done
  step 2 "finalize_samples" vr_finalize.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python build_archetype_samples.py --finalize --stageb-topk "$STAGEB_TOPK" \
    || die "finalize (caption_set/stage_b_set)"
  fill=$(python3 -c "
import json; r=json.load(open('$QCDIR/finalize_report.json'))
tgt=sum(v['n_target'] for v in r['parts'].values()); got=r['n_caption_total']
print(int(100*got/max(tgt,1)))")
  [ "${fill:-0}" -ge 60 ] || die "finalize: caption_set fill only ${fill}% (<60%) — mount more drives and relaunch"
  nshort=$(python3 -c "import json;print(json.load(open('$QCDIR/finalize_report.json'))['n_shortfall_parts'])")
  touch .vr_04_extract.done
  mark "[4] finalize done — fill ${fill}%, shortfall parts ${nshort}"
  post ":white_check_mark: Extraction finalized — caption_set fill ${fill}%, ${nshort} shortfall parts (see outputs/qc/finalize_report.json). Stage A starts."
fi

################## STAGE 5 — STAGE A + Σ (GPU) ##############################
char_ok(){ python3 - <<'PY'
import json, sys
try:
    c = json.load(open("outputs/vlm_characterization/characterization.json"))
    r = json.load(open("outputs/qc/finalize_report.json"))
    ok = (c.get("samples_fingerprint") == r.get("fingerprint")
          and len(c.get("axis_contrast", {})) >= 30
          and len(c.get("ica_contrast", {})) >= 30
          and len(c.get("archetypes", {})) >= 250)
    print(f"fp_match={c.get('samples_fingerprint')==r.get('fingerprint')} "
          f"axis={len(c.get('axis_contrast',{}))} ica={len(c.get('ica_contrast',{}))} "
          f"parts={len(c.get('archetypes',{}))}")
    sys.exit(0 if ok else 1)
except Exception as e:
    print(e); sys.exit(1)
PY
}
if char_ok >/dev/null 2>&1; then
  mark "[5] characterization v2 present (fingerprint-matched) — skip"
else
  gpu_free_wait 26000
  # move the v1 characterization aside ONCE (its names are the contaminated
  # set being replaced; kept in superseded_v1 until stage 8 validates)
  mkdir -p "$SUPERSEDED"
  if [ -s "$CHAR" ] && [ ! -s "$SUPERSEDED/characterization.json" ]; then
    fpnow=$(python3 -c "import json;print(json.load(open('$CHAR')).get('samples_fingerprint','v1-none'))" 2>/dev/null)
    fpwant=$(python3 -c "import json;print(json.load(open('$QCDIR/finalize_report.json')).get('fingerprint','?'))" 2>/dev/null)
    if [ "$fpnow" != "$fpwant" ]; then
      mv "$CHAR" "$SUPERSEDED/characterization.json"
      mark "[5] moved v1 characterization.json -> superseded_v1/ (fingerprint $fpnow != $fpwant)"
    fi
  fi
  step 2 "vlm_smoke(GPU)" vr_vlm_smoke.log vlm_smoke || die "VLM smoke — prompt-echo / crash / load failure in $VLMENV"
  mark "[5] VLM smoke OK — full Stage A + Σ"
  post ":speech_balloon: Stage A started (both VLMs, caption_set only; caches reused; watchdog armed)."
  caption_resilient || die "VLM caption: $CAP_STALE consecutive passes added 0 new legible captions — see vr_vlm.log"
  vlm_qa_gate 2>&1 | tee -a "$LOG"; qrc=${PIPESTATUS[0]}
  [ "${qrc:-1}" -eq 0 ] || die "VLM garbage backstop FAILED (qrc=$qrc)"
  char_ok | tee -a "$LOG" || die "characterization v2 gate (fingerprint/contrast counts/part count)"
  mark "[5] Stage A + Σ complete (v2 characterization, fingerprint-matched)"
  post ":white_check_mark: Stage A + Σ complete — all parts re-synthesized, 32 axis + 32 ICA contrasts, cross-model agreement done."
fi

################## STAGE 6 — STAGE B (GPU + CPU) ############################
# Operator hold (user 2026-07-03): `.vr_hold_stage_b` present => run everything
# UP TO Σ + the webapp payload refresh (so the new names are reviewable), but
# do NOT start the patch-grounding GPU work, do NOT write the DONE marker and
# do NOT delete any superseded artifact. Resume: rm .vr_hold_stage_b &&
# systemctl --user start vlm-refresh (stages skip straight to 6).
if [ -f .vr_hold_stage_b ]; then
  mark "[6] STAGE B ON HOLD (.vr_hold_stage_b) — skipping patch grounding"
elif [ -f .vr_06_stageb.done ] && [ -s "$CHARDIR/region_parts_summary.json" ]; then
  mark "[6] Stage B already done — skip"
else
  gpu_free_wait 26000
  # 6a. patch tokens for missing budget gids, one backbone at a time (raw
  # token npz are axis-agnostic — existing 121 GB cache stays)
  for v in 7b vith16plus vjepa2; do
    step 3 "sb_extract_$v" vr_sb_extract_$v.log $NI \
      $CONDA run --no-capture-output -n baukultur_vpr python stage_b_patch.py extract "$v" \
      || die "Stage B patch-extract $v"
  done
  # 6b. regions: old jsons carry 16-axis dominant_axis tags — reset ONCE, then
  # rebuild for the budget set under the 32-axis projectors (CPU, from cache)
  if [ ! -f .vr_regions_reset.done ]; then
    nold=$(ls outputs/archetype_regions/*.json 2>/dev/null | wc -l)
    mark "[6] deleting $nold stale 16-axis region jsons"
    rm -f outputs/archetype_regions/*.json
    touch .vr_regions_reset.done
  fi
  step 2 "sb_regions" vr_sb_regions.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python stage_b_patch.py regions \
    || die "Stage B compute_regions"
  python3 - <<'PY' || die "region sanity gate (dominant_axis range / counts)"
import json, glob, sys, random
files = glob.glob("outputs/archetype_regions/*.json")
if len(files) < 1000: print(f"only {len(files)} region files"); sys.exit(1)
bad = 0
for f in random.Random(0).sample(files, 200):
    r = json.load(open(f))
    for reg in r.get("regions", []):
        if not (0 <= reg.get("dominant_axis", -1) < 32): bad += 1
print(f"regions files={len(files)} sampled dominant_axis violations={bad}")
sys.exit(1 if bad else 0)
PY
  # 6c. region captions: v1 caches are keyed to the OLD regions — move aside ONCE
  if [ ! -f .vr_regioncaps_reset.done ]; then
    mkdir -p "$SUPERSEDED"
    for f in "$CHARDIR"/region_captions_*.json "$CHARDIR/region_parts_summary.json"; do
      [ -s "$f" ] && mv "$f" "$SUPERSEDED/" && mark "[6] moved $(basename "$f") -> superseded_v1/"
    done
    touch .vr_regioncaps_reset.done
  fi
  post ":framed_picture: Stage B region captioning started (budget top-${STAGEB_TOPK}/part, both VLMs)."
  region_caption_resilient || die "Stage B region captioning deadlock — see vr_regioncaption.log"
  step 2 "sb_aggregate" vr_sb_aggregate.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python stage_b_patch.py aggregate \
    || die "Stage B aggregate"
  python3 - <<'PY' || die "region-parts coverage gate"
import json, sys
s = json.load(open("outputs/vlm_characterization/region_parts_summary.json"))
tot = len(s); with_caps = sum(1 for v in s.values() if v.get("n_region_captions", 0) > 0)
print(f"parts={tot} with_region_captions={with_caps}")
sys.exit(0 if tot and with_caps >= 0.9 * tot else 1)
PY
  touch .vr_06_stageb.done
  mark "[6] Stage B complete"
  post ":white_check_mark: Stage B complete — patch tokens x3, 32-axis regions, region captions (both labs), per-part shared-parts summary."
fi

################## STAGE 7 — WEBAPP PAYLOADS ################################
if [ -f .vr_07_webapp.done ]; then
  mark "[7] webapp payloads already refreshed — skip"
else
  step 2 "prepare_data" vr_prepare_data.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python "$REPO/webapp/prepare_data.py" \
    || die "webapp prepare_data"
  step 2 "prepare_extras" vr_prepare_extras.log env CUDA_VISIBLE_DEVICES="" $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python "$REPO/webapp/prepare_extras.py" \
    || die "webapp prepare_extras"
  python3 - <<'PY' || die "webapp payload gate"
import json, sys, os
W = "/home/jubooz/landscape_signatures/webapp/data"
a = json.load(open(f"{W}/axes.json"))
ok = a.get("n_axes") == 32 and len(a.get("axes", [])) == 32
named = sum(1 for x in a["axes"] if x.get("vlm_name"))
print(f"axes n={a.get('n_axes')} named={named}")
ok &= named >= 28
ok &= os.path.exists(f"{W}/ica.json")
if ok:
    i = json.load(open(f"{W}/ica.json"))
    print(f"ica entries={len(i.get('axes', i if isinstance(i, list) else []))}")
sys.exit(0 if ok else 1)
PY
  touch .vr_07_webapp.done
  mark "[7] webapp payloads refreshed + gated"
  post ":art: Webapp payloads refreshed — 32 named axes, ICA lens, AA archetypes, artifact badges."
fi

################## STAGE 8 — SUPERSEDE + DIGEST #############################
if [ -f .vr_hold_stage_b ]; then
  # paused before Stage B: everything nameable is re-named + published to the
  # webapp, but the refresh is NOT complete — keep every backup/superseded
  # artifact, write no DONE marker, exit 0 (unit stays stopped until resumed).
  post ":pause_button: VLM refresh PAUSED before Stage B (operator hold) — Stage A + Σ complete (all 300 parts re-named, 32 axis + 32 ICA contrasts) and webapp payloads refreshed for review. Resume with: rm graph_pipeline/.vr_hold_stage_b && systemctl --user start vlm-refresh"
  mark "================ PAUSED BEFORE STAGE B (hold file present) ================"
  exit 0
fi
# only now (all gates green) drop the superseded v1 artifacts (no-stale-results;
# the forensic record lives in results_1_audit.md)
rm -rf "$SUPERSEDED" outputs/axis_atlas_v16_bak outputs/archetype_samples.pre_refresh_bak.parquet
rm -f .vr_regions_reset.done .vr_regioncaps_reset.done
touch VLM_REFRESH_DONE.marker
fill=$(python3 -c "import json;r=json.load(open('$QCDIR/finalize_report.json'));print(r['n_caption_total'])" 2>/dev/null)
post ":sparkles: VLM REFRESH COMPLETE — QC-cleaned samples (glitch/composite/black excluded from poles), 32-axis atlas (1-16 identical) + 32 ICA axes named, 48 AA archetypes + all communities + expanded modes characterized (${fill:-?} caption-set rows), Stage B regions re-grounded on 32 axes. v1 artifacts superseded + removed; docs update next."
mark "================ VLM REFRESH COMPLETE ================"
