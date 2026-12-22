#!/usr/bin/env bash
# _run_targeted_captions.sh — the TARGETED caption pass over the firing frames
# of the zone-specific 7B atoms (user ruling 2026-09-06 ~17:40, DECISIONS §8;
# registration v2/targeted_caption_pass_prereg.md). Strict-sequential,
# artifact-gated, resumable; every stage skips when its artifact exists.
#
#   [0] select   (CPU)  s40_targeted_caption_select.py     -> STORE/sample.parquet
#   [1] extract  (CPU)  s30_extract_images.py (corpus_tars) -> STORE/images/, images_manifest.parquet
#   [2] identity (GPU)  s30_identity_check.py (200 re-embeds, PASS bar median>=0.98 & min>=0.90)
#   [3] caption  (GPU)  per family: vLLM server (_serve_vllm.sh) + s30_serve_lane.py
#                       gemma4 only fits the 5090 (GPU 0); qwen35 / molmo2 take
#                       whichever card has >= 22 GB free and no other compute app
#   [4] terms    (CPU)  legc_corpus_extract.py -> STORE/caption_terms_cache.parquet
#   [5] marker   STORE/TARGETED_CAPTIONS_DONE.marker
#
# Launch (through the gate; the identity check loads the 7B on the host first):
#   systemd-run --user --unit=targeted-captions -p ManagedOOMPreference=avoid \
#     --working-directory=/home/jubooz/landscape_signatures \
#     /usr/bin/bash scripts/one_off/_gated_run.sh 45 targeted-captions \
#     /usr/bin/bash scripts/one_off/_run_targeted_captions.sh
# Env: TOP (default 300), MODELS (default "molmo2 qwen35 gemma4"), CONC (lane concurrency, 6).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
export CAPTION_STORE=${CAPTION_STORE:-$REPO/v2_data/caption_campaign/targeted/regional_atoms}
export CAPTION_SAMPLE=$CAPTION_STORE/sample.parquet
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
TOP=${TOP:-300}; MODELS=${MODELS:-"molmo2 qwen35 gemma4"}; CONC=${CONC:-6}
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PYV=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
LOG=$REPO/v2_data/logs/targeted_captions.log
mkdir -p "$CAPTION_STORE" "$REPO/v2_data/logs"
say(){ echo "[targeted $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ "${CAPTION_NOTIFY:-1}" != 0 ] || return 0; [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
die(){ say "FATAL: $1"; post ":x: targeted-captions ABORTED: $1"; exit 1; }
# the DONE marker means "every requested family is in the cache": a run asking for a family without a DONE.json proceeds
ALL_IN=1; for m in $MODELS; do [ -s "$CAPTION_STORE/captions/arm-empty_$m.DONE.json" ] || ALL_IN=0; done
[ -f "$CAPTION_STORE/TARGETED_CAPTIONS_DONE.marker" ] && [ "$ALL_IN" = 1 ] && { say "already DONE for MODELS='$MODELS'"; exit 0; }
say "=== targeted caption pass (PID $$) store=$CAPTION_STORE TOP=$TOP MODELS='$MODELS' ==="

# card picker: index of a card with >= NEED MiB free and no compute app of its own
# (the display card carries gnome-remote-desktop; that is not a compute app)
gpu_free(){ local g=$1 need=$2 f apps
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=gpu_bus_id,process_name --format=csv,noheader 2>/dev/null | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$g" | tr -d ' ')")
  [ "${f:-0}" -ge "$need" ] && [ "${apps:-1}" -eq 0 ]; }
# stdout of wait_gpu is the captured card id -> log-only messages inside (2026-09-07: the tee'd waiting line was
# captured into CUDA_VISIBLE_DEVICES and crashed the identity check). Also requires host RAM (the identity
# check loads the 7B on the host; other lanes' link/null stages hold up to ~115 GB).
RAM_NEED_G=${RAM_NEED_G:-40}
wait_gpu(){ local cands=$1 need=$2 w=0 ok=0 a
  while true; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    if [ "${a:-0}" -ge "$RAM_NEED_G" ]; then ok=$((ok+1)); else ok=0; fi
    if [ $ok -ge 2 ]; then for g in $cands; do gpu_free "$g" "$need" && { echo "$g"; return 0; }; done; fi
    [ $((w % 1800)) -eq 0 ] && echo "[targeted $(date '+%m-%d %H:%M:%S')]   waiting for a card in {$cands} with >= ${need} MiB free and no compute app, and >= ${RAM_NEED_G} G RAM (now ${a} G) (${w}s)" >> "$LOG"
    sleep 60; w=$((w + 60)); done; }

# ---- [0] select ----
if [ -s "$CAPTION_STORE/sample.parquet" ]; then say "[0] select present — skip"; else
  ( cd graph_pipeline && env CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" s40_targeted_caption_select.py --top "$TOP" --store "$CAPTION_STORE" ) >> "$LOG" 2>&1 || die "select"
  [ -s "$CAPTION_STORE/sample.parquet" ] || die "select produced no sample.parquet"
fi
# ---- [1] extract ----
if [ -s "$CAPTION_STORE/extract_report.json" ] && [ -s "$CAPTION_STORE/images_manifest.parquet" ]; then say "[1] extract present — skip"; else
  ( cd graph_pipeline && env CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" s30_extract_images.py ) >> "$LOG" 2>&1 || die "extract"
  say "[1] extract: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print({k:d[k] for k in ("sampled","on_disk","missing")})' "$CAPTION_STORE/extract_report.json")"
fi
# ---- [2] identity (GPU) ----
if [ -s "$CAPTION_STORE/identity_check.json" ] && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$CAPTION_STORE/identity_check.json"; then say "[2] identity PASS present — skip"; else
  G=$(wait_gpu "0 1" 20000); say "[2] identity check on GPU $G"
  ( cd graph_pipeline && env CUDA_VISIBLE_DEVICES=$G "$PY" s30_identity_check.py ) >> "$LOG" 2>&1 || die "identity check crashed"
  python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$CAPTION_STORE/identity_check.json" || die "identity check FAILED (bar median>=0.98 & min>=0.90) — wrong-images class; nothing captioned"
  say "[2] identity: $(cat "$CAPTION_STORE/identity_check.json" | tr -d '\n ')"
fi
# ---- [3] caption lanes ----
mkdir -p "$CAPTION_STORE/captions"
for m in $MODELS; do
  if [ -s "$CAPTION_STORE/captions/arm-empty_$m.DONE.json" ]; then say "[3] $m DONE — skip"; continue; fi
  # vLLM at 0.9 utilisation needs an EXCLUSIVE card: the 5090 is shared by the patch lane (s37 etc.), so the
  # single-card families are pinned to the 4090 (GPU 1, free after the screener); gemma4 (12B) only fits the 5090.
  case $m in gemma4) CANDS="0"; PORT=8791;; qwen35) CANDS="1"; PORT=8792;; molmo2) CANDS="1"; PORT=8793;; *) die "unknown family $m";; esac
  case $m in gemma4) HF=google/gemma-4-12B-it;; qwen35) HF=Qwen/Qwen3.5-9B;; molmo2) HF=allenai/Molmo2-O-7B;; esac
  for attempt in 1 2 3 4 5; do
    G=$(wait_gpu "$CANDS" 22000); say "[3] $m attempt $attempt: serving on GPU $G port $PORT"
    setsid /usr/bin/bash scripts/one_off/_serve_vllm.sh "$m" "$G" "$PORT" > "$CAPTION_STORE/.serve_$m.out" 2>&1 &
    SRV=$!
    for i in $(seq 1 130); do sleep 10; /usr/bin/grep -q HEALTHY "$CAPTION_STORE/.serve_$m.out" && break; kill -0 $SRV 2>/dev/null || break; done
    if ! /usr/bin/grep -q HEALTHY "$CAPTION_STORE/.serve_$m.out"; then say "  server for $m not healthy (attempt $attempt)"; kill -- -$SRV 2>/dev/null; sleep 60; continue; fi
    ( cd graph_pipeline && "$PYV" s30_serve_lane.py --model "$m" --served-model "$HF" --port "$PORT" --concurrency "$CONC" ) >> "$LOG" 2>&1; rc=$?
    kill -- -$SRV 2>/dev/null; sleep 20
    [ $rc -eq 0 ] && break
    say "  lane $m rc=$rc (attempt $attempt) — server retry"
  done
  [ -s "$CAPTION_STORE/captions/arm-empty_$m.DONE.json" ] || die "lane $m did not complete"
  say "[3] $m complete: $(cat "$CAPTION_STORE/captions/arm-empty_$m.DONE.json")"
  post ":speech_balloon: targeted captions: $m lane complete"
done
# ---- [4] terms cache (rebuilt whenever a family landed after the cache was written) ----
if [ -s "$CAPTION_STORE/caption_terms_cache.parquet" ] && [ -n "$(find "$CAPTION_STORE/captions" -name 'arm-empty_*.DONE.json' -newer "$CAPTION_STORE/caption_terms_cache.parquet" 2>/dev/null)" ]; then
  say "[4] a family landed after the cache — rebuilding the terms cache (and clearing the DONE marker)"
  rm -f "$CAPTION_STORE/caption_terms_cache.parquet" "$CAPTION_STORE/caption_terms_cache.provenance.json" "$CAPTION_STORE/TARGETED_CAPTIONS_DONE.marker"
fi
if [ -s "$CAPTION_STORE/caption_terms_cache.parquet" ]; then say "[4] terms cache present — skip"; else
  ( cd graph_pipeline && env CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" legc_corpus_extract.py ) >> "$LOG" 2>&1 || die "terms cache"
fi
touch "$CAPTION_STORE/TARGETED_CAPTIONS_DONE.marker"
say "DONE — $CAPTION_STORE (frames.parquet + caption_terms_cache.parquet are the s39 `terms` union inputs)"
post ":white_check_mark: targeted caption pass DONE — hand to the s39 terms re-run"
