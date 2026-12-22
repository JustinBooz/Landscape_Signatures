#!/usr/bin/env bash
# Release §2: support-adaptive regionalization (national 500-m lattice + 12 inspection windows at 100 m).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
export TOKEN_SCORES_R=256 TOKEN_SCORES_OUT=token_scores TOKEN_SCORES_STORE=/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925
export ADAPTIVE_REGIONS_OUT=spatial_regions_adaptive ADAPTIVE_REGIONS_STORE=/media/jubooz/DISK_3/v2_spatial_regions_adaptive_store_20260927
exec >> v2_data/logs/spatial_field_regions_adaptive.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "adaptive regions start $(date -Is)"
$PY scripts/one_off/spatial_field_regions_adaptive.py battery
O=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive
[[ -s $O/bin_complete.json ]] || bash scripts/one_off/_gated_run.sh 40 adaptive-bin "$PY" scripts/one_off/spatial_field_regions_adaptive.py bin
[[ -s $O/national_complete.json ]] || bash scripts/one_off/_gated_run.sh 40 adaptive-national "$PY" scripts/one_off/spatial_field_regions_adaptive.py national
echo "adaptive national done $(date -Is)"
bash scripts/one_off/_gated_run.sh 40 adaptive-windows "$PY" scripts/one_off/spatial_field_regions_adaptive.py windows
echo "adaptive windows done $(date -Is)"
bash scripts/one_off/_gated_run.sh 10 adaptive-render "$PY" scripts/one_off/spatial_field_regions_adaptive.py render
echo "adaptive regions complete $(date -Is)"
