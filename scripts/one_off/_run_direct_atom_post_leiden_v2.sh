#!/usr/bin/env bash
# After the exact direct-token graph + Leiden: the established post-partition chain (steps 7-14) and the
# co-equal paradigms (HDBSCAN via step 9, soft mixture, cross-paradigm) under the same tag. Waits for the labels.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 SETTLE_S=60
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec >> v2_data/logs/direct_atom_post_leiden.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TAG=${TAG:-sketch2048_atomtoken_exact}
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
LABELS=$OUT/leiden_${TAG}_k50_snn_jaccard_res100_seed0.npy
echo "post-Leiden driver start $(date -Is), waiting for $LABELS"
while [[ ! -s "$LABELS" ]]; do
  systemctl --user is-active --quiet direct-atom-leiden-only-20260925.service || { echo "Lane B unit not active and no labels yet $(date -Is)"; sleep 300; }
  sleep 60
done
echo "labels present $(date -Is)"
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=$TAG REFERENCE_ONLY=1
cd graph_pipeline
CUDA_VISIBLE_DEVICES="" bash ../scripts/one_off/_gated_run.sh 60 direct-atom-post-7-9 "$PY" run_pipeline.py --start 7 --end 9
# s09c_soft_mixture / s07h_cross_paradigm (centroid + soft-mixture paradigms) need a vector space; on this tag
# that would be the demoted pooled 127-d mean or the 2,048-d sketch. Not run here: needs a ruling on which
# space (if any) stands in for the exact token kernel. HDBSCAN (step 9) runs on the exact neighbor graph.
CUDA_VISIBLE_DEVICES=1 bash ../scripts/one_off/_gated_run.sh 60 direct-atom-post-10-14 "$PY" run_pipeline.py --start 9.5
echo "post-Leiden chain done ($TAG) $(date -Is)"
