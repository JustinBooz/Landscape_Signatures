#!/usr/bin/env bash
# Re-run s06 Leiden on the exact direct-token graph after the 22:17 oom-kill (s05 graph already on disk).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=90 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/direct_atom_lane_b.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TAG=sketch2048_atomtoken_exact
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=$TAG REFERENCE_ONLY=1
echo "Leiden-only driver start $(date -Is)"
cd graph_pipeline
bash ../scripts/one_off/_gated_run.sh 65 direct-atom-leiden "$PY" s06_leiden.py
echo "Lane B graph + Leiden done ($TAG) $(date -Is)"
