#!/usr/bin/env bash
# Pilot of the exact atom-space Gram pass on 10 shards (4090). Read-only on the archive.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=30
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >> v2_data/logs/sparse_atom_gram_pilot.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 30 sparse-atom-gram-pilot "$PY" \
  scripts/one_off/sparse_atom_full_gram.py pilot --gpu 1
echo "gram pilot done $(date -Is)"
