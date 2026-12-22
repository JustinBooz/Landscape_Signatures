#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=12
OUTPUT_ROOT=/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1
exec >> "$OUTPUT_ROOT/neighborhood_v2_run.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" - <<'PY'
import sys, unittest
sys.path.insert(0,'scripts/one_off')
import national_study_neighborhoods_v2_20261007 as corrected
sys.modules['national_study_neighborhoods_20261007']=corrected
import test_national_study_neighborhoods_20261007 as battery
r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(battery))
if not r.wasSuccessful():raise SystemExit(1)
PY
sha256sum scripts/one_off/national_study_neighborhoods_v2_20261007.py scripts/one_off/test_national_study_neighborhoods_20261007.py > "$OUTPUT_ROOT/neighborhood_v2_instrument.sha256"
for STAGE in population activity buildings; do
 "$PY" -u scripts/one_off/national_study_neighborhoods_v2_20261007.py --out "$OUTPUT_ROOT" --radii 512 1024 2048 --stage "$STAGE" --workers 12
done
