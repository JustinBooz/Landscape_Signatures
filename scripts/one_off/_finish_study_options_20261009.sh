#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=/media/jubooz/EXTERNAL_3/human_study_options_20261009
exec >> "$OUT/finish.log" 2>&1
if [ ! -e "$OUT/coverage/FIT.json" ]; then
  echo 'Waiting for complete model coverage fit'
  exit 1
fi
if [ ! -e "$OUT/coverage/OPTIONS.json" ]; then "$PY" -u scripts/one_off/run_study_review_accelerated_20261009.py scripts/one_off/collect_study_review_options_20261009.py collect; fi
if [ ! -e "$OUT/metadata_option_receipt.json" ]; then "$PY" -u scripts/one_off/add_study_metadata_options_20261009.py; fi
if [ ! -e "$OUT/option_metadata_receipt.json" ]; then "$PY" -u scripts/one_off/collect_study_review_options_20261009.py metadata; fi
if [ ! -e "$OUT/option_view_receipt.json" ]; then "$PY" -u scripts/one_off/collect_study_view_scores_20261009.py; fi
(
  if [ ! -e "$OUT/single_photo_receipt.json" ]; then "$PY" -u scripts/one_off/package_study_options_20261009.py photos; fi
) > "$OUT/single_photos.log" 2>&1 &
PHOTO_PID=$!
if [ ! -e "$OUT/option_profile_receipt.json" ]; then "$PY" -u scripts/one_off/run_study_review_accelerated_20261009.py scripts/one_off/study_option_profile_diagnostics_20261009.py > "$OUT/profiles.log" 2>&1; fi
wait "$PHOTO_PID"
if [ "${STUDY_DEFER_REVIEW:-0}" = 1 ]; then exit 0; fi
"$PY" -u scripts/one_off/package_study_options_20261009.py package
node scripts/one_off/test_study_options_browser_20261009.cjs
"$PY" -u scripts/one_off/verify_study_options_20261009.py
