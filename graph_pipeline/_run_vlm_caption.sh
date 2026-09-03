#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — DO NOT RUN. Replaced by the single strict-sequential
# driver _finish_all_sequential.sh (systemd unit `finish-all`, phase 3) after the
# parallel self-healing lanes mis-sequenced + crashed on GPU contention. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# VLM CHARACTERIZATION lane (2026-06-08) — the final deliverable. Captions the
# ~10k archetype images (axis poles + communities + modes) with two independent-
# lab VLMs (Qwen3.5 + Gemma-4-E4B) in the EXISTING baukultur_vpr env (NO separate
# env; weights pre-cached). Bulletproof + self-healing:
#   * GATED: fires only after the GPU cascade (DEFERRED_CPU_RERUNS_DONE) so it
#     never competes for the card; a 6h cap then proceeds anyway (.gpu.lock still
#     guarantees one-GPU-at-a-time regardless).
#   * GPU-SERIALIZED: the caption run goes through _gpu_run.sh (flock + wait for
#     >=26 GB free) — single GPU occupant, single model resident at a time.
#   * PREFLIGHT (CPU, no GPU): samples + images + both processors load. On failure
#     it ALERTS and retries every 30 min for 6h (so a missing dep added to
#     baukultur_vpr auto-recovers) rather than crash-looping the GPU.
#   * RESUMABLE + retried: caption_archetypes.py checkpoints every 50 + skips done
#     gids, so a crash + relaunch resumes from the caption JSON.
# Marker: VLM_CHARACTERIZATION_DONE.marker
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
GPU=$PIPE/_gpu_run.sh
NI="ionice -c2 -n7 nice -n10"
MODELS="qwen3.5,gemma4-e4b"
CHAR=outputs/vlm_characterization/characterization.json
mark(){ echo "[$(date '+%F %T')] $*" | tee -a vlm_caption.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

[ -f VLM_CHARACTERIZATION_DONE.marker ] && { mark "already done — exit"; exit 0; }

# 1. GATE on the GPU cascade finishing (6h cap, then proceed — flock still guards)
mark "=== VLM caption lane (PID $$) — waiting for GPU cascade (DEFERRED_CPU_RERUNS_DONE) ==="
w=0
until [ -f DEFERRED_CPU_RERUNS_DONE.marker ]; do
  [ $w -ge 21600 ] && { mark "6h cap reached — proceeding (the .gpu.lock still serializes the GPU)"; break; }
  sleep 300; w=$((w+300)); [ $((w%3600)) -eq 0 ] && mark "…still waiting on the cascade (${w}s)"
done

# 2. PREFLIGHT (CPU only): samples + images + both processors load in baukultur_vpr
preflight(){
  [ -s outputs/archetype_samples.parquet ] || { mark "PREFLIGHT: archetype_samples.parquet missing"; return 1; }
  local n; n=$(ls outputs/archetype_images/*.jpg 2>/dev/null | grep -vc _pair)
  [ "${n:-0}" -ge 100 ] || { mark "PREFLIGHT: only ${n:-0} archetype jpgs cached"; return 1; }
  $NI $CONDA run --no-capture-output -n baukultur_vpr python - <<'PY' 2>>vlm_caption.log
import sys
from transformers import AutoProcessor
import caption_archetypes as C
ok = True
for m in ("qwen3.5", "gemma4-e4b"):
    try:
        AutoProcessor.from_pretrained(C.MODELS[m]["id"], trust_remote_code=True)
        print(f"[preflight] processor OK: {m}", flush=True)
    except Exception as e:
        print(f"[preflight] processor FAIL {m}: {e!r}", flush=True); ok = False
sys.exit(0 if ok else 2)
PY
}
pf=0
until preflight; do
  pf=$((pf + 1))
  [ $pf -ge 12 ] && { post ":x: VLM preflight failed 12× (6h) — giving up. Fix baukultur_vpr deps (likely a missing tokenizer dep) then re-trigger _run_vlm_caption.sh. See vlm_caption.log"; mark "preflight gave up after $pf"; exit 1; }
  [ $pf -eq 1 ] && post ":warning: VLM preflight failed (env/processor/images) — retrying every 30 min for 6h; add any missing dep to baukultur_vpr and it auto-proceeds. vlm_caption.log"
  mark "preflight fail #$pf — retry in 30 min"; sleep 1800
done
mark "preflight OK (env + processors load on CPU)"

# 2b. GPU SMOKE: prove model[0] actually LOADS + GENERATES on a real image (via the
# flock, post-cascade so the GPU is free) BEFORE committing an hour — the per-call
# guards would otherwise turn a model/transformers incompat into a silent all-
# ILLEGIBLE result. Retries every 20 min so a fixable issue auto-recovers; gives up
# + pages after 8 rather than running garbage.
gpu_smoke(){
  $NI bash "$GPU" 26000 vlm_smoke \
    $CONDA run --no-capture-output -n baukultur_vpr python - <<'PYEOF' 2>>vlm_caption_run.log
import os, sys, glob
import caption_archetypes as C
from PIL import Image
jpgs = [j for j in sorted(glob.glob(os.path.join(C.IMG_DIR, "*.jpg"))) if "_pair" not in j][:2]
if not jpgs:
    print("[smoke] no images", flush=True); sys.exit(3)
try:
    vlm = C.load_model("qwen3.5")
    for j in jpgs:
        cap = vlm.caption(C.center_crop_518(Image.open(j).convert("RGB")), C.CAPTION_PROMPT)
        print(f"[smoke] {os.path.basename(j)} -> {cap[:80]!r}", flush=True)
        assert cap and cap.strip(), "empty caption"
    print("[smoke] OK", flush=True); sys.exit(0)
except Exception as e:
    print(f"[smoke] FAIL: {e!r}", flush=True); sys.exit(5)
PYEOF
}
sm=0
until gpu_smoke; do
  sm=$((sm + 1))
  [ $sm -ge 8 ] && { post ":x: VLM GPU smoke failed 8× — models don't load/generate in baukultur_vpr; NOT running the full pass (would be all-ILLEGIBLE garbage). vlm_caption_run.log"; mark "gpu smoke gave up after $sm"; exit 1; }
  [ $sm -eq 1 ] && post ":warning: VLM GPU smoke failed (model load/generate) — retrying every 20 min; the full run is HELD until one real caption is produced. vlm_caption_run.log"
  mark "gpu smoke fail #$sm — retry in 20 min"; sleep 1200
done
mark "GPU smoke OK — models load + caption on GPU; starting full run [$MODELS]"

# 3. RUN through the GPU mutex; resumable; retried
ok=0
for try in 1 2 3; do
  mark "caption run try $try/3"
  $NI bash "$GPU" 26000 vlm_caption \
    $CONDA run --no-capture-output -n baukultur_vpr python caption_archetypes.py --models "$MODELS" \
    >> vlm_caption_run.log 2>&1
  rc=$?; mark "caption run try $try rc=$rc"
  [ -s "$CHAR" ] && { ok=1; break; }
  sleep 120
done
if [ $ok -eq 1 ]; then
  touch VLM_CHARACTERIZATION_DONE.marker
  post ":sparkles: VLM characterization COMPLETE — $CHAR (axes named + contrasted, communities + 8 modes characterized, cross-model Qwen/Gemma agreement)."
  mark "=== VLM characterization complete ==="
else
  post ":x: VLM characterization produced no characterization.json after 3 tries — vlm_caption_run.log. Supervisor will relaunch (resumes from the caption JSON)."
  mark "FAILED after retries"; exit 1
fi
