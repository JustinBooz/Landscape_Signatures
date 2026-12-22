#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
REPO=$PWD
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> "$REPO/v2_data/logs/atom_field_fast_chain.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
SRC=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_v1_20260925
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
while [[ ! -s "$SRC/complete.json" ]]; do
  systemctl --user is-active --quiet atom-field-fast-geometry-v2-20260925.service || {
    echo 'Region-mean export stopped before completion'; exit 1;
  }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 16 atom-field-fast-compact "$PY" scripts/one_off/prepare_atom_field_fast_geometry_variant.py run
cd graph_pipeline
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=native127 REFERENCE_ONLY=1
export CUDA_VISIBLE_DEVICES=0 S04_MAX_SHARD_GB=10 S04_VRAM_BUDGET_GB=24
bash ../scripts/one_off/_gated_run.sh 35 atom-field-fast-knn "$PY" run_pipeline.py --only 4
echo "Mask-aware region-mean kNN ready $(date -Is)" > "$OUT/MASKAWARE_KNN_READY.marker"
