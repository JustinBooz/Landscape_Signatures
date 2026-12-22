#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=90
exec >> v2_data/logs/atom_field_code_aggregate.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [[ ! -f graph_pipeline/outputs_v2_vitl_exterior_atom_code_field_v1_20260925/fit_complete.json ]]; do sleep 45; done
bash scripts/one_off/_gated_run.sh 24 atom-field-code-aggregate "$PY" scripts/one_off/atom_field_code_aggregate.py run
