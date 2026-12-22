#!/usr/bin/env bash
# After the scale sweep: cluster stability (step 7) over the 39 partitions, then the assembly (14); each tolerated.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 SETTLE_S=60 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1
exec >> v2_data/logs/direct_atom_post_leiden.log 2>&1
echo "post-sweep steps start $(date -Is)"
cd graph_pipeline
for step in 7 7.5 14; do
  if bash ../scripts/one_off/_gated_run.sh 40 direct-atom-postsweep-$step /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python run_pipeline.py --only $step; then echo "post-sweep step $step done $(date -Is)"; else echo "post-sweep step $step FAILED rc=$? $(date -Is) (continues)"; fi
done
echo "post-sweep steps done $(date -Is)"
