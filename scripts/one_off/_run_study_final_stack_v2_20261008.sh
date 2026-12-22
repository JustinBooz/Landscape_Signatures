#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=12 GDAL_CACHEMAX=128
OUTPUT_ROOT=/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1
exec >> "$OUTPUT_ROOT/final_stack_v2.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_national_study_point_context_20261007.py
"$PY" scripts/one_off/test_national_study_social_20261007.py
"$PY" scripts/one_off/test_national_study_terrain_20261007.py
"$PY" scripts/one_off/test_national_study_cultural_context_20261007.py
sha256sum scripts/one_off/national_study_point_context_20261007.py scripts/one_off/national_study_social_20261007.py scripts/one_off/national_study_terrain_20261007.py v2/human_study_completion_extensions_20261007.md > "$OUTPUT_ROOT/final_stack_v2_instrument.sha256"
"$PY" -u scripts/one_off/national_study_point_context_20261007.py --workers 1 --radii 512 1024 2048
"$PY" -u scripts/one_off/prepare_study_reference_context_v2_20261007.py
for STAGE in demography education; do
 "$PY" -u scripts/one_off/national_study_social_20261007.py --radii 512 1024 2048 --stage "$STAGE"
done
while [ ! -f "$OUTPUT_ROOT/dem_source/DONE.json" ]; do
 if systemctl --user is-failed --quiet study-dem-acquisition-20261007; then exit 1; fi
 sleep 15
done
"$PY" -u scripts/one_off/national_study_terrain_20261007.py --radii 512 1024 2048 --workers 3 --threads-per-worker 2

while [ ! -f "$OUTPUT_ROOT/neighborhood_geometry/DONE.json" ]; do
 if systemctl --user is-failed --quiet study-geometry-repair-20261007; then exit 1; fi
 sleep 15
done

"$PY" scripts/one_off/test_national_study_cultural_context_20261007.py
sha256sum scripts/one_off/national_study_cultural_context_20261007.py v2/human_study_completion_extensions_20261007.md > "$OUTPUT_ROOT/cultural_instrument.sha256"
"$PY" -u scripts/one_off/national_study_cultural_context_20261007.py --radii 512 1024 2048
"$PY" scripts/one_off/test_study_environment_predictors_20261007.py
"$PY" -u scripts/one_off/derive_study_environment_predictors_20261007.py --radii 512 1024 2048
"$PY" scripts/one_off/test_study_composition_20261007.py
"$PY" -u scripts/one_off/derive_study_composition_20261007.py --radii 512 1024 2048
"$PY" scripts/one_off/test_study_metadata_bundle_20261007.py
"$PY" -u scripts/one_off/study_metadata_bundle_20261007.py verify --radii 512 1024 2048
cat > "$OUTPUT_ROOT/projection_engineering_columns.json" <<'JSON'
["ndvi_mean", "landuse_settlement_point_fraction", "building_union_cover_fraction_estimate", "terrain_elevation_mean_m", "population_BBTOT_reported_density_per_ha_lower", "water_accessible_2020__distance_m"]
JSON
"$PY" -u scripts/one_off/study_metadata_bundle_20261007.py project --radius 1024 --columns-json "$OUTPUT_ROOT/projection_engineering_columns.json" --out "$OUTPUT_ROOT/projection_engineering_r1024"
"$PY" -u scripts/one_off/catalog_study_national_readiness_20261007.py
