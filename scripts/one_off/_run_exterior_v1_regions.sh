#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export SETTLE_S=60 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
exec >> "$PWD/v2_data/logs/exterior_v1_regions.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -f graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/NUMERICAL_CHAIN_DONE.marker ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-numerical-chain-20260925.service || { echo 'Numerical producer stopped';exit 1; }
  sleep 45
done
for stage in battery fields regions persist compare; do
  bash scripts/one_off/_gated_run.sh 40 "exterior-v1-regions-$stage" "$PY" scripts/one_off/exterior_v1_region_discovery.py "$stage"
done
