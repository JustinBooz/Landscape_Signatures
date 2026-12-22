#!/usr/bin/env bash
# Co-equal centroid (s07h) and soft-mixture (s09c) paradigms on the direct-token tag with the fragment
# floor the scale sweep reports at (communities >= 100 images: 924 of 514,146 labels, 96.5 % of the
# corpus). Without the floor s07h tried a 200k x 514k responsibility matrix (383 GiB, 09:07) and s09c
# would fit 257k-1M-component mixtures. CLUSTER_MIN_SIZE / SOFTMIX_KREF_FLOOR are the steps' own
# registered floor switches (rigor.effective_partition, s09c._kref_for_tag); n_dropped is reported.
set -euo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 SETTLE_S=60
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1
export CLUSTER_MIN_SIZE=100 SOFTMIX_KREF_FLOOR=100
exec >> ../v2_data/logs/direct_atom_vector_steps.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "paradigms (floor 100) start $(date -Is)"
for mod in s07h_cross_paradigm s09c_soft_mixture; do
  if bash ../scripts/one_off/_gated_run.sh 50 direct-atom-$mod-f100 "$PY" -m $mod; then echo "$mod done $(date -Is)"; else echo "$mod FAILED rc=$? $(date -Is) (continues)"; fi
done
echo "vector steps chain done $(date -Is)"
