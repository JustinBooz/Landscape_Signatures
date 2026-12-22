#!/usr/bin/env bash
# Release pass of the spatial-field regionalization (user 2026-09-27 00:28): sensitivities by family
# (source removal / source re-weighting / direction weighting), observed-vs-smoothed cells, at both field
# widths. 256: fields rebuilt in the sums layout (store on DISK_3) -> regions -> render; 1,024: regions -> render.
# Photographs are reused (per-archive progress files); maps, tables and pages are regenerated.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=60 CUDA_VISIBLE_DEVICES="" REGIONS_WORKERS=5
exec >> v2_data/logs/spatial_field_regions_release.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "release pass start $(date -Is)"
export TOKEN_SCORES_R=256 TOKEN_SCORES_OUT=token_scores TOKEN_SCORES_STORE=/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925
export SPATIAL_REGIONS_OUT=spatial_regions SPATIAL_REGIONS_STORE=/media/jubooz/DISK_3/v2_spatial_regions_256_store_20260927
$PY scripts/one_off/spatial_field_regions.py battery
bash scripts/one_off/_gated_run.sh 30 sfr-release-256-fields "$PY" scripts/one_off/spatial_field_regions.py fields
bash scripts/one_off/_gated_run.sh 30 sfr-release-256-regions "$PY" scripts/one_off/spatial_field_regions.py regions
bash scripts/one_off/_gated_run.sh 16 sfr-release-256-render "$PY" scripts/one_off/spatial_field_regions.py render
echo "release 256 done $(date -Is)"
export TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925
export SPATIAL_REGIONS_OUT=spatial_regions_r1024 SPATIAL_REGIONS_STORE=/media/jubooz/DISK_3/v2_spatial_regions_r1024_store_20260926
$PY scripts/one_off/spatial_field_regions.py battery
bash scripts/one_off/_gated_run.sh 40 sfr-release-1024-regions "$PY" scripts/one_off/spatial_field_regions.py regions
bash scripts/one_off/_gated_run.sh 16 sfr-release-1024-render "$PY" scripts/one_off/spatial_field_regions.py render
echo "release 1024 done $(date -Is)"
echo "spatial field regions release complete $(date -Is)"
