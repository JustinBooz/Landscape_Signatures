#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=/media/jubooz/EXTERNAL_3/human_study_options_20261009
# Run only after both preparation lanes exit successfully; do not publish partial menus.
test -f "$OUT/single_photo_receipt.json"
test -f "$OUT/temporal_places/PANORAMAS_COMPLETE.json"
"$PY" -c "import json; from pathlib import Path; p=Path('$OUT/temporal_places/INDEPENDENT_REVIEW_VERIFICATION.json'); r=json.loads(p.read_text()); assert r['passed'] and r.get('stitched_panoramas')==392"
"$PY" -u scripts/one_off/package_study_options_20261009.py package
"$PY" scripts/one_off/test_study_tar_stream_20261009.py
node scripts/one_off/test_study_options_browser_20261009.cjs
"$PY" -u scripts/one_off/verify_study_options_20261009.py
