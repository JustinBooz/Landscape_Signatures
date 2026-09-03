#!/bin/bash
# Stage B — cross-backbone patch-level grounding (vlm_characterization_spec.md Mechanism B).
# Runs AFTER the image-level VLM (gated on FINISH_ALL_DONE) so it NEVER shares the GPU. Order,
# one GPU job at a time:
#   1. extract patch tokens + last-block attention, ONE backbone at a time (GPU, baukultur_vpr —
#      has the DINOv3 torch.hub + the vjepa2 repo). Attention via the last-block surgery
#      (DINOv3 SDPA->eager; V-JEPA2 xformers->eager). Skips images already cached.
#   2. cross-backbone saliency + salient regions (CPU): axis / A(attn consensus, all 3) /
#      B(full whitened-subspace energy) / C(blend) -> tagged region boxes per image.
#   3. region captioning, both VLMs, ONE at a time (GPU, vlm_gemma4): REGION_PROMPT on the
#      red-box 518 crop; --no-synth so it does NOT re-run the image-level stage Σ.
#   4. aggregate region parts per archetype (CPU).
# Idempotent (every step skips existing) + self-healing (systemd Restart=on-failure).
# Marker: STAGE_B_DONE.marker.  Launch:
#   systemd-run --user --collect -u stage-b -p Restart=on-failure -p RestartSec=30 \
#     -p ManagedOOMPreference=avoid -p StartLimitIntervalSec=7200 -p StartLimitBurst=4 \
#     --working-directory=PIPE /usr/bin/bash PIPE/_run_stage_b.sh
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
NI="ionice -c2 -n7 nice -n10"
THREADS="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a stage_b.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
retry(){ local n="$1" nm="$2"; shift 2; local t=0 rc=1
  while [ $t -lt "$n" ]; do t=$((t+1)); mark "START $nm (try $t/$n)"; "$@"; rc=$?
    mark "END $nm try $t rc=$rc"; [ $rc -eq 0 ] && return 0; sleep 60; done; return $rc; }
free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
# Block until >= need MB free, sustained over 2 polls (the 7B extractor needs ~28 GB).
gpu_free_wait(){ local need="${1:-26000}" w=0 ok=0 f
  while true; do
    f=$(free_mb); f=${f:-0}
    if [ "$f" -ge "$need" ]; then ok=$((ok + 1)); [ $ok -ge 2 ] && { mark "GPU free (${f}MB >= ${need}) — proceeding"; return 0; }
    else ok=0; fi
    [ $((w % 600)) -eq 0 ] && mark "…waiting for >=${need}MB GPU free (now ${f}MB)"
    sleep 30; w=$((w + 30))
  done; }
# GOOD (non-ILLEGIBLE, non-garbage) region captions banked so far — the progress metric for the
# region-caption retry (single source of truth = caption_archetypes._is_garbage), so junk/CUDA
# stubs can't fake progress.
region_good_count(){ "$CONDA" run --no-capture-output -n vlm_gemma4 python - <<'PY' 2>/dev/null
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
# PROGRESS-GATED region captioning (mirrors the finish-all driver, user 2026-06-09): retry as long
# as GOOD region captions keep accruing; rc==0 = stage_b finished cleanly; give up ONLY after
# CAP_STALE consecutive zero-progress passes. caption_archetypes aborts+checkpoints on a CUDA fault
# (fresh-context resume re-attempts the image) so an intermittent 5090 glitch can never end us early.
region_caption_resilient(){
  local pass=0 stale=0 before after rc CAP_STALE=4
  while :; do
    before=$(region_good_count); before=${before:-0}
    pass=$((pass + 1)); mark "START region_caption (pass $pass; good_regions=$before; stale=$stale/$CAP_STALE)"
    $NI "$CONDA" run --no-capture-output -n vlm_gemma4 python caption_archetypes.py \
      --models gemma4-e4b,qwen3.5 --patch --no-synth > stage_b_caption.log 2>&1
    rc=$?
    after=$(region_good_count); after=${after:-0}
    mark "END region_caption (pass $pass) rc=$rc good_regions=$before->$after"
    [ $rc -eq 0 ] && return 0
    if [ "$after" -gt "$before" ]; then stale=0
    else stale=$((stale + 1)); mark "WARN region_caption pass $pass added 0 good regions (stale=$stale/$CAP_STALE)"
      [ "$stale" -ge "$CAP_STALE" ] && return 1
    fi
    sleep 60
  done; }

[ -f STAGE_B_DONE.marker ] && { mark "already done — exit"; exit 0; }

# gate: WAIT (no premature cap — the image-level VLM runs ~a day, longer than any cap; a stuck VLM
# is a separate problem the operator notices) for FINISH_ALL_DONE, THEN confirm the GPU is actually
# free. Both guards keep Stage B from ever sharing the card with the running captioner.
mark "=== Stage B (PID $$) — waiting for FINISH_ALL_DONE (image-level VLM done) ==="
w=0
until [ -f FINISH_ALL_DONE.marker ]; do
  sleep 300; w=$((w + 300)); [ $((w % 3600)) -eq 0 ] && mark "…waiting on FINISH_ALL_DONE (${w}s)"
done
mark "FINISH_ALL_DONE present — confirming the GPU is genuinely free before any extraction"
gpu_free_wait 26000

# 1. patch extraction — ONE backbone at a time (GPU)
for v in 7b vith16plus vjepa2; do
  retry 3 "extract_$v" $NI $CONDA run --no-capture-output -n baukultur_vpr \
    python stage_b_patch.py extract "$v" > "stage_b_extract_$v.log" 2>&1 \
    || { post ":x: Stage B patch-extract $v failed (stage_b_extract_$v.log)"; exit 1; }
done

# 2. cross-backbone saliency + regions (CPU-forced — cannot touch the GPU)
retry 2 "regions" env CUDA_VISIBLE_DEVICES="" $THREADS $NI $CONDA run --no-capture-output \
  -n baukultur_vpr python stage_b_patch.py regions > stage_b_regions.log 2>&1 \
  || { post ":x: Stage B compute_regions failed (stage_b_regions.log)"; exit 1; }

# 3. region captioning — both VLMs, ONE at a time (GPU, vlm_gemma4); --no-synth = no image-level
#    re-synth. PROGRESS-GATED (no fixed cap): grinds through crash/resume as long as good region
#    captions accrue; only a genuine zero-progress deadlock stops it.
region_caption_resilient \
  || { post ":x: Stage B region captioning DEADLOCK — 4 passes with no new good regions (stage_b_caption.log)"; exit 1; }

# 4. aggregate region parts per archetype (CPU)
retry 2 "aggregate" env CUDA_VISIBLE_DEVICES="" $THREADS $NI $CONDA run --no-capture-output \
  -n baukultur_vpr python stage_b_patch.py aggregate > stage_b_aggregate.log 2>&1 \
  || mark "aggregate WARN (non-fatal)"

touch STAGE_B_DONE.marker
post ":framed_picture: Stage B COMPLETE — cross-backbone patch grounding: tokens+attention x3 (incl. V-JEPA2 surgery), 4-signal saliency (axis/A/B/C + set-algebra), region captions (both labs), per-archetype shared parts."
mark "=== Stage B complete ==="
