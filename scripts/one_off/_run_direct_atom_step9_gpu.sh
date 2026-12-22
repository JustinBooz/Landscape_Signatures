#!/usr/bin/env bash
# Step 9 (auxiliary HDBSCAN) on the exact direct-token graph with the GPU visible: s09 drives the cuGraph MST
# stage (rapids_umap env) per min_samples tier, then CPU HDBSCAN on the cached MST. My earlier driver hid the GPUs.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 SETTLE_S=60
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec >> v2_data/logs/direct_atom_post_leiden.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TAG=${TAG:-sketch2048_atomtoken_exact}
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=$TAG REFERENCE_ONLY=1
echo "step 9 GPU driver start $(date -Is) (card 1)"
cd graph_pipeline
if bash ../scripts/one_off/_gated_run.sh 60 direct-atom-post-9-gpu "$PY" run_pipeline.py --only 9; then echo "step 9 done $(date -Is)"; else echo "step 9 FAILED rc=$? $(date -Is)"; fi
