#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_CACHEMAX=256
OUTPUT_ROOT=/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/completion_v1/supplement_benchmark
mkdir -p "$OUTPUT_ROOT"
exec >> "$OUTPUT_ROOT/run.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_environment_supplements_20261007.py > "$OUTPUT_ROOT/certification.log" 2>&1
"$PY" scripts/one_off/test_study_profile_context_20261007.py > "$OUTPUT_ROOT/profile_certification.log" 2>&1
sha256sum scripts/one_off/derive_environment_supplements_20261007.py scripts/one_off/test_environment_supplements_20261007.py scripts/one_off/derive_study_profile_context_20261007.py scripts/one_off/test_study_profile_context_20261007.py v2/environment_supplement_certification_20261007.md > "$OUTPUT_ROOT/instrument.sha256"
"$PY" - <<'PY'
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq
b=Path('/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/completion_v1');p=b/'supplement_benchmark/locations.parquet'
if not p.exists():
 t=pq.read_table(b/'neighborhood_benchmark/locations.parquet').to_pylist()
 t.extend([dict(location_id='engineering_zurich_centre',easting=2683200.,northing=1247300.),dict(location_id='engineering_zurich_boundary',easting=2683000.,northing=1253000.)])
 pq.write_table(pa.Table.from_pylist(t),p)
PY
"$PY" -u scripts/one_off/derive_environment_supplements_20261007.py --locations "$OUTPUT_ROOT/locations.parquet" --radii 512 1024 2048 --out "$OUTPUT_ROOT/measurements"
"$PY" -u scripts/one_off/verify_environment_completion_20261007.py > "$OUTPUT_ROOT/../verification.log" 2>&1
"$PY" scripts/one_off/catalog_environment_readiness_20261007.py
