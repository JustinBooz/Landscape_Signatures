#!/usr/bin/env bash
# Battery of the GPU exact rerank against the certified numba kernel (light; runs beside other GPU-0 work).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >> v2_data/logs/direct_atom_exact_gpu_rerank_battery.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/direct_atom_exact_gpu_rerank.py battery --gpu "${GPU:-0}"
echo "rerank battery done $(date -Is)"
