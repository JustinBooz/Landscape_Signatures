#!/usr/bin/env bash
# Post-Leiden steps that need only labels and the exact neighbor graph: 9 (HDBSCAN on the kNN graph), 11 spatial,
# 12 external, 13 negative controls, 14 assembly. Steps 8 (medoids), 9.5 (FINCH) and 10 (UMAP) need a vector
# space for the tag; on the direct-token tag none is admitted without a ruling (see CAMPAIGN_STATUS). Each step is
# attempted independently and a failure is logged, not fatal.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 SETTLE_S=60
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/direct_atom_post_leiden.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TAG=${TAG:-sketch2048_atomtoken_exact}
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=$TAG REFERENCE_ONLY=1
echo "post-Leiden v3 driver start $(date -Is): label/graph steps only"
cd graph_pipeline
for step in 9 11 12 13 14; do
  if bash ../scripts/one_off/_gated_run.sh 60 direct-atom-post-$step "$PY" run_pipeline.py --only $step; then
    echo "step $step done $(date -Is)"
  else
    echo "step $step FAILED rc=$? $(date -Is) (chain continues)"
  fi
done
echo "post-Leiden v3 chain done ($TAG) $(date -Is)"
