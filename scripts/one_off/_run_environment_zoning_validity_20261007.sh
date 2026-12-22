#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_CACHEMAX=256
OUTPUT_ROOT=/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/completion_v1
exec >> "$OUTPUT_ROOT/zoning_validity.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_environment_zoning_validity_20261007.py > "$OUTPUT_ROOT/zoning_validity_certification.log" 2>&1
"$PY" -u scripts/one_off/repair_environment_zoning_validity_20261007.py
SUPPLEMENT_ROOT="$OUTPUT_ROOT/supplement_benchmark"
"$PY" scripts/one_off/test_environment_supplements_20261007.py > "$SUPPLEMENT_ROOT/certification.log" 2>&1
sha256sum scripts/one_off/derive_environment_supplements_20261007.py scripts/one_off/test_environment_supplements_20261007.py scripts/one_off/derive_study_profile_context_20261007.py scripts/one_off/test_study_profile_context_20261007.py v2/environment_supplement_certification_20261007.md > "$SUPPLEMENT_ROOT/instrument.sha256"
"$PY" -u scripts/one_off/derive_environment_supplements_20261007.py --locations "$SUPPLEMENT_ROOT/locations.parquet" --radii 512 1024 2048 --out "$SUPPLEMENT_ROOT/measurements"
"$PY" -u scripts/one_off/verify_environment_completion_20261007.py > "$OUTPUT_ROOT/verification.log" 2>&1
"$PY" scripts/one_off/catalog_environment_readiness_20261007.py
