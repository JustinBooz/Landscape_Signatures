#!/bin/bash
# STRICT SEQUENTIAL FINISHER (user 2026-06-08, after killing the parallel lanes that
# mis-sequenced the vjepa2 pca1024 rebuild against parity's phase-C s07e).
# Order, EXACTLY as instructed:  (1) finish PARITY  ->  (2) finish WP1/WP2  ->  (3) VLM.
# ONE GPU JOB AT A TIME: this is a single driver that runs each heavy step as its OWN
# subprocess; when a subprocess exits, its CUDA context + VRAM are fully released
# before the next starts -> no GPU overlap, no OOM (the CUDA-702 crash was contention).
# s19 ALWAYS on GPU (S19_DEVICE=cuda + a device=GPU(cuda) log assertion; aborts if not).
# Every step is artifact-verified + idempotent (.fa_*.done sub-markers) so a crash +
# relaunch resumes from the last completed step. Unit is Restart=on-failure.
# GPU env routing (memory): s04 kNN + s19 + VLM = baukultur_vpr; s06 Leiden = rapids_umap
# (cuGraph) or it SILENTLY falls to slow CPU.  Final marker: FINISH_ALL_DONE.marker
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
ALIGN="$PIPE/outputs/cross_variant_alignment.parquet"
NI="ionice -c2 -n7 nice -n10"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
LOG=finish_all.log
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
# step <retries> <name> <logfile> <cmd...> : run cmd, capture to logfile, retry on failure
step(){ local n="$1" nm="$2" lf="$3"; shift 3; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "  START $nm (try $t/$n) -> $lf"
    "$@" >"$lf" 2>&1; rc=$?; mark "  END $nm try $t rc=$rc"
    [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }
die(){ mark "FATAL: $1"; post ":x: finish-all ABORTED at: $1 (see $LOG + the step log). Self-heals on relaunch from the last .fa_*.done."; exit 1; }

# ---- VLM resilience: PROGRESS-GATED retry + GARBAGE backstop (user 2026-06-09) -----------------
# GOOD-caption tally across the live caption jsons. SINGLE source of truth = caption_archetypes
# .caption_status (status=='good'), so "progress" can never be faked by echo/refusal/degenerate
# junk or CUDA-fault stubs, and the .broken_* quarantines are ignored.
good_caption_count(){ "$CONDA" run --no-capture-output -n "${VLMENV:-vlm_gemma4}" python - <<'PY' 2>/dev/null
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
# Progress-gated VLM captioning. Each pass is a fresh-context resume (caption_archetypes checkpoints,
# drops CUDA-fault stubs + re-attempts garbage on reload). We retry FOR AS LONG AS the GOOD-caption
# count keeps growing — NO fixed cap, because an intermittent-but-progressing GPU glitch (the no-ECC
# 5090) must never make us quit before the work is actually done (user 2026-06-09). Give up ONLY
# after CAP_STALE consecutive passes that add ZERO new good captions: a genuine deadlock or an
# all-garbage model (the latter is then caught explicitly by vlm_qa_gate).
CAP_STALE=4
caption_resilient(){
  local lf=fa_vlm.log CHAR=outputs/vlm_characterization/characterization.json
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
# Final garbage backstop: characterization.json may exist, but verify it rests on REAL captions, not
# echo/degenerate junk. Per attempted model the good-fraction must clear 0.7 (the GPU-smoke bar) and
# the total must be substantial — surfaces a silently-garbage model instead of shipping on it.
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
if total < 5000:
    print(f"[qa] FAIL: only {total} good captions (<5000 floor)"); sys.exit(8)
print("[qa] PASS"); sys.exit(0)
PY
}

[ -f FINISH_ALL_DONE.marker ] && { mark "FINISH_ALL_DONE.marker present — nothing to do"; exit 0; }
[ -s "$ALIGN" ] || die "cross_variant_alignment.parquet missing ($ALIGN)"

mark "================ STRICT SEQUENTIAL FINISH (PID $$) ================"
post ":hourglass_flowing_sand: Strict-sequential finish started: PARITY -> WP1/WP2 -> VLM. One GPU job at a time; s19 on GPU; vjepa2 pca1024 regenerated clean."

###################### PHASE 1 — FINISH PARITY ##############################
# 1) Regenerate vjepa2 pca1024 (s04 kNN GPU / s05 graph CPU / s06 Leiden GPU-rapids),
#    ALONE on the GPU, in-sequence. Back up the (verified-valid) files first so a
#    recompute crash can never lose them; restore on failure.
if [ -f .fa_vjepa2_pca1024.done ]; then
  mark "[1] vjepa2 pca1024 already regenerated — skip"
else
  mark "[1] regenerating vjepa2 pca1024 (s04->s05->s06), GPU alone"
  BK="outputs_vjepa2/.pca1024_backup"
  if [ ! -d "$BK" ]; then
    mkdir -p "$BK"
    mv -f outputs_vjepa2/neighbors_k100_pca1024.npy "$BK"/ 2>/dev/null
    mv -f outputs_vjepa2/graph_snn_jaccard_k100_pca1024.npz "$BK"/ 2>/dev/null
    mv -f outputs_vjepa2/leiden_pca1024_k100_snn_jaccard_res100_seed*.npy "$BK"/ 2>/dev/null
    mv -f outputs_vjepa2/leiden_pca1024_k100_snn_jaccard_res100_seed*.meta.json "$BK"/ 2>/dev/null
    mark "  backed up validated pca1024 files -> $BK"
  fi
  rm -f outputs_vjepa2/_sharded_ckpt_*pca1024* 2>/dev/null
  restore(){ mark "  restoring validated backup after failure"; mv -f "$BK"/* outputs_vjepa2/ 2>/dev/null; }
  V=(env LANDSCAPE_VARIANT=vjepa2 REDUCTION_TAG=pca1024 LEAN_COMPARISON=1)
  step 3 "vjepa2_pca1024_s04(kNN/GPU)"   fa_vjepa2_s04.log "${V[@]}" $NI $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 4 || { restore; die "vjepa2 pca1024 s04 kNN"; }
  step 2 "vjepa2_pca1024_s05(graph/CPU)" fa_vjepa2_s05.log "${V[@]}" $NI $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 5 || { restore; die "vjepa2 pca1024 s05 graph"; }
  step 3 "vjepa2_pca1024_s06(Leiden/GPU-rapids)" fa_vjepa2_s06.log "${V[@]}" $NI $CONDA run --no-capture-output -n rapids_umap python run_pipeline.py --only 6 || { restore; die "vjepa2 pca1024 s06 Leiden"; }
  c=$(ls outputs_vjepa2/leiden_pca1024_k100_snn_jaccard_res100_seed*.npy 2>/dev/null | wc -l)
  [ "$c" -ge 5 ] || { restore; die "vjepa2 pca1024 leiden: only $c/5 seeds after recompute"; }
  rm -rf "$BK"; touch .fa_vjepa2_pca1024.done; mark "[1] vjepa2 pca1024 REGENERATED ($c seeds) — backup cleared"
fi

# 2) s07e consensus for ALL 3 backbones — now every run sees all 15 labelings.
for cfg in "7b:native4096" "vith16plus:native1280" "vjepa2:native1664"; do
  IFS=: read -r VA TA <<< "$cfg"; sm=".fa_s07e_$VA.done"
  [ -f "$sm" ] && { mark "[2] s07e $VA done — skip"; continue; }
  step 3 "s07e_$VA" fa_s07e_$VA.log env CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python -m s07e_cross_method_consensus || die "s07e $VA"
  grep -q "vjepa2:pca1024" fa_s07e_$VA.log || die "s07e $VA STILL missing vjepa2:pca1024 (sequencing failed)"
  touch "$sm"; mark "[2] s07e $VA done (consensus over 15 labelings incl vjepa2:pca1024)"
done

# 3) s20 STL-concordance for vith + vjepa2 over the final leiden set.
for cfg in "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VA TA OUT <<< "$cfg"; sm=".fa_s20_$VA.done"
  [ -f "$sm" ] && { mark "[3] s20 $VA done — skip"; continue; }
  rm -f "$OUT/stl_partition_sweep.parquet" "$OUT/stl_concordance_report.json"
  step 3 "s20_$VA" fa_s20_$VA.log env LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python s20_stl_concordance.py || die "s20 $VA"
  [ -s "$OUT/stl_concordance_report.json" ] || die "s20 $VA: no stl_concordance_report.json"
  touch "$sm"; mark "[3] s20 $VA done"
done
post ":white_check_mark: PHASE 1 PARITY complete — vjepa2 pca1024 regenerated clean, s07e x3 over 15 labelings, s20 vith+vjepa2."

###################### PHASE 2 — FINISH WP1/WP2 #############################
# 4) s19 7B nesting — GPU ONLY (produces the missing outputs/ws1_nesting.parquet).
if [ -s outputs/ws1_nesting.parquet ]; then
  mark "[4] s19 7B nesting present — skip"
else
  step 3 "s19_7b(GPU)" fa_s19_7b.log env LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 S19_DEVICE=cuda $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python s19_unit_geometry.py --force || die "s19 7B nesting"
  grep -q "device=GPU(cuda)" fa_s19_7b.log || die "s19 7B did NOT run on GPU (device=GPU(cuda) absent) — REFUSING"
  [ -s outputs/ws1_nesting.parquet ] || die "s19 7B: ws1_nesting.parquet not written"
  mark "[4] s19 7B nesting done (GPU-verified)"
fi

# 5) s07k gap-axis sensitivity x3 (CPU).
for cfg in "7b:native4096" "vith16plus:native1280" "vjepa2:native1664"; do
  IFS=: read -r VA TA <<< "$cfg"; sm=".fa_s07k_$VA.done"
  [ -f "$sm" ] && { mark "[5] s07k $VA done — skip"; continue; }
  step 3 "s07k_$VA" fa_s07k_$VA.log env LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python s07k_sensitivity.py --gap-ks 50,200 || die "s07k $VA"
  touch "$sm"; mark "[5] s07k $VA done"
done

# 6) s14 FINAL ASSEMBLY x3 — the master per-image parquet + cluster summary
#    (candidate_signature_flag) MERGE the gates/columns we just refreshed: the
#    regenerated vjepa2 pca1024, s07e x3, s20 vith+vjepa2, the new 7B s19 nesting,
#    and s07k. The on-disk s14 predates ALL of tonight's work, so it's stale. CPU,
#    ~15s each. Must run AFTER parity + WP1/WP2 so it folds everything in.
for cfg in "7b:native4096:outputs" "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VA TA OUT <<< "$cfg"; sm=".fa_s14_$VA.done"
  [ -f "$sm" ] && { mark "[6] s14 $VA done — skip"; continue; }
  step 3 "s14_$VA" fa_s14_$VA.log env LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA $THREADS $NI \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 14 || die "s14 $VA"
  [ -s "$OUT/landscape_embedding_analysis_master.parquet" ] || die "s14 $VA: master parquet not written"
  touch "$sm"; mark "[6] s14 $VA done (master parquet + cluster summary refreshed)"
done
post ":white_check_mark: PHASE 2 WP1/WP2 complete — s19 7B nesting (GPU) + s07k x3 + s14 final assembly x3 (gates refreshed)."

###################### PHASE 3 — VLM ########################################
if [ -s outputs/vlm_characterization/characterization.json ]; then
  mark "[7] VLM characterization present — skip"
else
  [ -s outputs/archetype_samples.parquet ] || die "VLM: archetype_samples.parquet missing"
  njpg=$(ls outputs/archetype_images/*.jpg 2>/dev/null | grep -vc _pair)
  [ "${njpg:-0}" -ge 100 ] || die "VLM: only ${njpg:-0} archetype jpgs cached"
  # VLM env: vlm_gemma4 = clone of baukultur_vpr with transformers 5.10.2 (gemma4-capable;
  # baukultur_vpr's 5.3.0 cannot load `model_type: gemma4` -> the 2026-06-09 crash-loop). torch
  # is the SAME cu128 nightly (cloned). gemma-4-E4B + Qwen3.5 both verified to load+generate here.
  VLMENV=vlm_gemma4
  # GPU smoke: caption ~20 real images with BOTH models BEFORE the full pass and REJECT the
  # two failure modes we actually hit on 2026-06-09 — (1) prompt-echo (Qwen restating the task
  # instead of describing) and (2) a CUDA crash. A 1-image smoke passed then the run died at
  # scale; this catches the echo on every image and a load/early-crash. gemma4-e4b first.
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
  step 2 "vlm_smoke(GPU)" fa_vlm_smoke.log vlm_smoke || die "VLM smoke — prompt-echo / crash / load failure in $VLMENV"
  mark "[7] VLM smoke OK (gemma4-e4b + qwen3.5 clean in $VLMENV) — running full characterization"
  # PROGRESS-GATED, not count-capped (user 2026-06-09): caption_resilient retries as long as good
  # captions keep accruing and gives up ONLY on a genuine zero-progress deadlock — an intermittent-
  # but-progressing 5090 glitch can no longer make us quit early (qwen3.5 alone needs ~13 crash-
  # resume passes here). The garbage backstop then proves the result rests on real captions.
  caption_resilient || die "VLM caption: $CAP_STALE consecutive passes added 0 new legible captions (genuine deadlock / all-garbage / synthesis stall) — see fa_vlm.log"
  [ -s outputs/vlm_characterization/characterization.json ] || die "VLM: no characterization.json after run"
  vlm_qa_gate 2>&1 | tee -a "$LOG"; qrc=${PIPESTATUS[0]}
  [ "${qrc:-1}" -eq 0 ] || die "VLM garbage backstop FAILED (qrc=$qrc) — characterization rests on echo/degenerate captions (see the [qa] lines above + fa_vlm.log)"
  mark "[7] VLM characterization done (garbage backstop passed)"
fi

touch FINISH_ALL_DONE.marker
post ":sparkles: FINISH-ALL COMPLETE — PARITY (vjepa2 pca1024 + s07e x3 + s20) -> WP1/WP2 (s19 7B GPU + s07k x3 + s14 final-assembly x3) -> VLM characterization. One GPU job at a time throughout; s19 ran on GPU."
mark "================ FINISH-ALL COMPLETE ================"
