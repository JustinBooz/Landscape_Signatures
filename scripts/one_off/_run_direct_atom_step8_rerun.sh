#!/usr/bin/env bash
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 SETTLE_S=60 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1
exec >> v2_data/logs/direct_atom_vector_steps.log 2>&1
echo "step 8 rerun (reference k/graph fix) start $(date -Is)"
cd graph_pipeline
if bash ../scripts/one_off/_gated_run.sh 50 direct-atom-vec-8-rerun /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python run_pipeline.py --only 8; then echo "step 8 rerun done $(date -Is)"; else echo "step 8 rerun FAILED rc=$? $(date -Is)"; fi
