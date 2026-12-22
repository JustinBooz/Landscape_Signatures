#!/usr/bin/env bash
# Deliverable 4, second pass: regions -> render on the finished fields (variant-support rule 09:00: a
# replicate / hold-out clusters the cells it supports; unsupported cells count as unstable / sensitive).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=60 CUDA_VISIBLE_DEVICES="" REGIONS_WORKERS=5
exec >> v2_data/logs/spatial_field_regions.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "spatial field regions pass 2 start $(date -Is)"
bash scripts/one_off/_gated_run.sh 20 spatial-field-regions-regions "$PY" scripts/one_off/spatial_field_regions.py regions
echo "regions done $(date -Is)"
bash scripts/one_off/_gated_run.sh 16 spatial-field-regions-render "$PY" scripts/one_off/spatial_field_regions.py render
echo "spatial field regions complete $(date -Is)"
