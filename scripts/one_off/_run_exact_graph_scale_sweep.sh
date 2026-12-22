#!/usr/bin/env bash
# Deliverable 4 scale sweep on the 4090 (rapids_umap env, cuGraph Leiden), then the per-scale columns.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 SETTLE_S=60 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1
exec >> v2_data/logs/exact_graph_scale_sweep.log 2>&1
echo "scale sweep driver start $(date -Is)"
for attempt in 1 2 3; do
  if bash scripts/one_off/_gated_run.sh 40 exact-graph-scale-sweep /home/jubooz/anaconda3/envs/rapids_umap/bin/python scripts/one_off/exact_graph_scale_sweep.py; then break; fi
  echo "sweep attempt $attempt failed $(date -Is); retrying in 120 s"; sleep 120
done
echo "scale sweep driver done $(date -Is)"
