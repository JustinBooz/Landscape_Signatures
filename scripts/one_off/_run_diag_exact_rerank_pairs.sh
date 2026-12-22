#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
exec >> v2_data/logs/diag_exact_rerank_pairs.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/_diag_exact_rerank_pairs.py
echo "diag done $(date -Is)"
