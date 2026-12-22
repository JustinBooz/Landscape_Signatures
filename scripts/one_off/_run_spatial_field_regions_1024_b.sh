#!/usr/bin/env bash
# Deliverable 4 on all 1,024 directions, second launch: sparse-matrix binning (one pass per weighting).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=90 CUDA_VISIBLE_DEVICES="" REGIONS_WORKERS=4
export TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925
export SPATIAL_REGIONS_OUT=spatial_regions_r1024 SPATIAL_REGIONS_STORE=/media/jubooz/DISK_3/v2_spatial_regions_r1024_store_20260926
exec >> v2_data/logs/spatial_field_regions_1024.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "1024-direction regionalization relaunch (sparse binning) $(date -Is)"
$PY scripts/one_off/spatial_field_regions.py battery
bash scripts/one_off/_gated_run.sh 30 spatial-field-regions-1024-fields "$PY" scripts/one_off/spatial_field_regions.py fields
echo "fields done $(date -Is)"
bash scripts/one_off/_gated_run.sh 40 spatial-field-regions-1024-regions "$PY" scripts/one_off/spatial_field_regions.py regions
echo "regions done $(date -Is)"
bash scripts/one_off/_gated_run.sh 16 spatial-field-regions-1024-render "$PY" scripts/one_off/spatial_field_regions.py render
echo "spatial field regions 1024 complete $(date -Is)"
