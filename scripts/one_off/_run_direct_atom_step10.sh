#!/usr/bin/env bash
# UMAP diagnostic (step 10) on the direct-token tag, relaunched after the stratified sampler fix
# (s10 2026-09-26: sort-based grouping replaces per-label full scans; identical draws).
set -euo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 NUMBA_NUM_THREADS=12 SETTLE_S=60
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1
exec >> ../v2_data/logs/direct_atom_vector_steps.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "step 10 relaunch (sampler fix) start $(date -Is)"
if bash ../scripts/one_off/_gated_run.sh 50 direct-atom-vec-10b "$PY" run_pipeline.py --only 10; then echo "step 10 done $(date -Is)"; else echo "step 10 FAILED rc=$? $(date -Is)"; fi
