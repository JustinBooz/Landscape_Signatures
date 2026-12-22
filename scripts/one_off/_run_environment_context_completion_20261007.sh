#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_CACHEMAX=256
OUTPUT_ROOT=/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/completion_v1
exec >> "$OUTPUT_ROOT/context_continuation.log" 2>&1
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/test_environment_completion_20261007.py > "$OUTPUT_ROOT/context_certification.log" 2>&1
sha256sum scripts/one_off/complete_environment_metadata_20261007.py scripts/one_off/environment_measurements_20261007.py scripts/one_off/test_environment_completion_20261007.py v2/environment_metadata_completion_20261007.md > "$OUTPUT_ROOT/context_instrument.sha256"
exec /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/complete_environment_metadata_20261007.py --stage context
