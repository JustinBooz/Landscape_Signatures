#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=0 SETTLE_S=120
exec >> v2_data/logs/f3_exterior_v1.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
echo "Region-masked F3 prepare $(date -Is)"
bash scripts/one_off/_gated_run.sh 30 f3-exterior-v1-prepare "$PY" scripts/one_off/f3_exterior_v1.py prepare
echo "Region-masked F3 fit queued $(date -Is)"
bash scripts/one_off/_gated_run.sh 70 f3-exterior-v1-fit "$PY" scripts/one_off/f3_exterior_v1.py derive
printf '%s\n' "$(date -Is) region-masked three-family F3 numerical fit complete" > graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/f3_exterior_v1_20260925/F3_FIT_DONE.marker
