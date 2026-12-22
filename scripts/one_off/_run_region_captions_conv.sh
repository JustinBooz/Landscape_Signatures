#!/usr/bin/env bash
# Caption backfill on the CONVERGED region dictionary (v2/region_crop_captions_prereg.md §5b; user 2026-09-17 14:35):
# wait for the three COOLED markers and the converged chain's consensus atoms (atoms.parquet with consensus_mutual_best),
# re-select the square crops on the converged core (the e40 selection is set aside; crops and frames already on DISK_1
# are reused by the skip-if-exists stages), then run the registered square-crop driver end to end: extract → crop →
# identity check → caption lanes (molmo2 + gemma4) → statistic; then the name-precision measure and the source-2
# validation on the converged codes. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/region_captions_conv.log
STORE=$REPO/v2_data/caption_campaign/targeted/region_crops; B=graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64
say(){ echo "[captions-conv $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
until [ -f "${B}_s0_conv/COOLED" ] && [ -f "${B}_s1_conv/COOLED" ] && [ -f "${B}_s2_conv/COOLED" ]; do say "waiting for the three COOLED markers"; sleep 900; done
until $PY -c "import pandas as pd,sys; a=pd.read_parquet('${B}_s0_conv/atoms.parquet'); sys.exit(0 if 'consensus_mutual_best' in a.columns and 'seed_stable' in a.columns else 1)" 2>/dev/null; do say "waiting for the converged chain (panel → link → consensus) to write atoms.parquet with the core columns"; sleep 900; done
if [ ! -f "$STORE/conv_selection.marker" ]; then
  say "re-selecting the square crops on the converged core"
  [ -f "$STORE/sample.parquet" ] && mv "$STORE/sample.parquet" "$STORE/sample_e40.parquet"
  [ -f "$STORE/frames_full/sample.parquet" ] && mv "$STORE/frames_full/sample.parquet" "$STORE/frames_full/sample_e40.parquet"
  rm -f "$STORE/images_manifest.parquet" "$STORE/extract_report.json" "$STORE/frames.parquet" "$STORE/crop_check.json" "$STORE/frames_full/images_manifest.parquet" "$STORE/frames_full/extract_report.json"
  ( cd graph_pipeline && env CAPTION_STORE=$STORE S36_TAG=conv CUDA_VISIBLE_DEVICES= "$PY" s37c_region_crop_select.py select ) >> "$LOG" 2>&1 || { say "ABORT: select"; exit 1; }
  echo "$(date '+%F %H:%M') conv" > "$STORE/conv_selection.marker"
fi
say "running the registered square-crop driver (extract → crop → identity → captions → terms)"
S36_TAG=conv /usr/bin/bash scripts/one_off/_run_region_crop_captions.sh || { say "ABORT: square-crop driver"; exit 1; }
say "name precision + source-2 validation on the converged codes"
( cd graph_pipeline && env CAPTION_STORE=$STORE S36_TAG=conv CUDA_VISIBLE_DEVICES= "$PY" s37d_name_precision.py run ) >> "$LOG" 2>&1 || say "s37d rc!=0"
# DISABLED 2026-09-21 (audit F26): s37b validates names against the split-half bar that F20 withdrew; a run writes a
# fresh CHANNEL_B_VALIDATION_DONE marker and a "validated" count that downstream code can mistake for naming evidence.
# It stays off until the contrastive replacement is registered and battery-certified.
say "s37b skipped: its bar was withdrawn by F20 (F26)"
say "=== CAPTION BACKFILL ON THE CONVERGED REGION DICTIONARY DONE ==="
