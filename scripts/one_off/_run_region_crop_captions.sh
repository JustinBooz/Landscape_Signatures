#!/usr/bin/env bash
# _run_region_crop_captions.sh — SOURCE 3: prompt-free captions on REGION CROPS of the ViT-L element atoms
# (prereg v2/region_crop_captions_prereg.md, user 2026-09-15 "ok, build source 3"). Strict-sequential, artifact-gated,
# resumable; every stage skips when its artifact exists. PREP_ONLY=1 stops after the crops (CPU stages only).
#   [0] select   (CPU)  s37c_region_crop_select.py select  -> STORE/sample.parquet, STORE/frames_full/sample.parquet
#   [1] extract  (CPU)  s30_extract_images.py on frames_full (corpus_tars resolver) -> frames_full/images, images_manifest
#   [2] crop     (CPU)  s37c_region_crop_select.py crop     -> STORE/images/<crop_id>.jpg, frames.parquet, images_manifest, crop_check
#   [3] identity (GPU)  s30_identity_check.py on frames_full (200 frames re-embedded through the 7B; PASS bar median>=0.98 & min>=0.90)
#   [4] captions (GPU)  _run_targeted_captions.sh with CAPTION_STORE=STORE, MODELS="molmo2 gemma4" (its own stages 0-2 skip on the artifacts)
#   [5] terms    (CPU)  s37c_region_crop_terms.py run       -> STORE/terms/
# Launch: systemd-run --user -p ManagedOOMPreference=avoid --unit region-crops --working-directory=/home/jubooz/landscape_signatures \
#           /usr/bin/bash scripts/one_off/_gated_run.sh 40 region-crops /usr/bin/bash scripts/one_off/_run_region_crop_captions.sh
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
STORE=$REPO/v2_data/caption_campaign/targeted/region_crops
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/region_crops.log; mkdir -p "$REPO/v2_data/logs"
say(){ echo "[region-crops $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ say "FATAL: $1"; exit 1; }
# [0]
if [ -s "$STORE/sample.parquet" ]; then say "[0] select present — skip"; else
  ( cd graph_pipeline && env CAPTION_STORE=$STORE CUDA_VISIBLE_DEVICES= "$PY" s37c_region_crop_select.py select ) >> "$LOG" 2>&1 || die "select"; fi
# [1]
if [ -s "$STORE/frames_full/images_manifest.parquet" ] && [ -s "$STORE/frames_full/extract_report.json" ]; then say "[1] full frames present — skip"; else
  ( cd graph_pipeline && env CAPTION_STORE=$STORE/frames_full CAPTION_SAMPLE=$STORE/frames_full/sample.parquet CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" s30_extract_images.py ) >> "$LOG" 2>&1 || die "extract"
  say "[1] extract: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print({k:d[k] for k in ("sampled","on_disk","missing")})' "$STORE/frames_full/extract_report.json")"; fi
# [2]
if [ -s "$STORE/extract_report.json" ] && [ -s "$STORE/images_manifest.parquet" ]; then say "[2] crops present — skip"; else
  ( cd graph_pipeline && env CAPTION_STORE=$STORE CUDA_VISIBLE_DEVICES= "$PY" s37c_region_crop_select.py crop --workers 8 ) >> "$LOG" 2>&1 || die "crop (or crop_check FAIL)"
  say "[2] crop: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print({k:d[k] for k in ("sampled","on_disk","missing","crop_check")})' "$STORE/extract_report.json")"; fi
[ "${PREP_ONLY:-0}" = 1 ] && { say "PREP_ONLY — stopping after the crops"; exit 0; }
# [3] identity on the FULL frames (GPU)
if [ -s "$STORE/frames_full/identity_check.json" ] && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$STORE/frames_full/identity_check.json"; then say "[3] identity PASS present — skip"; else
  G=""; for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -ge 20000 ] && { G=$g; break; }; done
  [ -n "$G" ] || die "no card with >= 20 GB free for the identity check"
  ( cd graph_pipeline && env CAPTION_STORE=$STORE/frames_full CUDA_VISIBLE_DEVICES=$G "$PY" s30_identity_check.py ) >> "$LOG" 2>&1 || die "identity check crashed"
  python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$STORE/frames_full/identity_check.json" || die "identity check FAILED — wrong-frames class; nothing captioned"
fi
cp -f "$STORE/frames_full/identity_check.json" "$STORE/identity_check.json"
# [4] caption lanes (the targeted driver; its stages 0-2 skip on the artifacts above)
if [ -f "$STORE/TARGETED_CAPTIONS_DONE.marker" ]; then say "[4] captions DONE — skip"; else
  env CAPTION_STORE=$STORE MODELS="molmo2 gemma4" /usr/bin/bash scripts/one_off/_run_targeted_captions.sh || die "caption lanes"; fi
# [5]
if [ -f "$STORE/terms/REGION_CROP_TERMS_DONE.marker" ]; then say "[5] terms DONE — skip"; else
  ( cd graph_pipeline && env CAPTION_STORE=$STORE CUDA_VISIBLE_DEVICES= "$PY" s37c_region_crop_terms.py run ) >> "$LOG" 2>&1 || die "terms"; fi
say "ALL DONE — $STORE/terms/region_crop_terms_report.md"
