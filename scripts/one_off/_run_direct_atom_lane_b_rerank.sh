#!/usr/bin/env bash
# Lane B: audited proposer family -> exhaustive sketch kNN (GPUs) -> GPU exact rerank -> s05/s06 chain.
# The (family, K) choice is read from the registered rule's output (family_audit.json), never typed here.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=45
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKETCH_KNN_OUT=/media/jubooz/DISK_2/v2_direct_atom_sketch_knn_w2048_20260925
exec >> v2_data/logs/direct_atom_lane_b.log 2>&1
echo "lane B driver v5 (query-block partitioned workers) start $(date -Is)"
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python

retry() {  # name gpu cmd...   up to 6 attempts, 60 s apart; the worker resumes from receipts
  local name=$1 gpu=$2; shift 2
  for attempt in 1 2 3 4 5 6; do
    if CUDA_VISIBLE_DEVICES=$gpu bash scripts/one_off/_gated_run.sh 20 "$name" "$@"; then return 0; fi
    echo "$name attempt $attempt failed at $(date -Is); retrying in 60 s"; sleep 60
  done
  echo "$name failed 6 times"; return 1
}
S2048=/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_w2048_20260925
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
FAMILY=sketch2048; KSEL=150; SK=$S2048
echo "lane B rerank driver start $(date -Is) family=$FAMILY K=$KSEL"
[[ -s $SKETCH_KNN_OUT/complete.json ]] || { echo "kNN not complete"; exit 1; }
# 3. exact rerank of the selected K on both cards (rounds alternate cards; a busy card's rounds run on card 1 afterwards)
TAG=${FAMILY}_atomtoken_exact
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 20 exact-rerank-prepare "$PY" scripts/one_off/direct_atom_exact_gpu_rerank.py prepare --candidates $SKETCH_KNN_OUT --k $KSEL --tag $TAG
NR=$($PY -c "import json;print(len(json.load(open('$G/exact_rerank/contract.json'))['rounds']))")
free0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' ')
if [[ "$free0" -ge 17000 ]]; then
  ( retry exact-rerank-gpu0 0 "$PY" scripts/one_off/direct_atom_exact_gpu_rerank.py worker --gpu 0 --rounds 0:$NR ) & p0=$!
  retry exact-rerank-gpu1 1 "$PY" scripts/one_off/direct_atom_exact_gpu_rerank.py worker --gpu 1 --rounds 0:$NR
  wait $p0
else
  echo "GPU0 busy: all rounds on the 4090"
  retry exact-rerank-gpu1-any 1 "$PY" scripts/one_off/direct_atom_exact_gpu_rerank.py worker --gpu 1 --rounds 0:$NR --any-round
fi
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 30 exact-rerank-finalize "$PY" scripts/one_off/direct_atom_exact_gpu_rerank.py finalize
echo "exact rerank done $(date -Is)"
# 4. graph + Leiden on the exact top-50 (existing steps, new tag)
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
GRAPH=graph_snn_jaccard_k50_${TAG}.npz
mkdir -p /media/jubooz/DISK_1/v2_direct_atom_graph_20260925
[[ -e "$OUT/$GRAPH" || -L "$OUT/$GRAPH.tmp.npz" ]] || ln -s /media/jubooz/DISK_1/v2_direct_atom_graph_20260925/$GRAPH "$OUT/$GRAPH.tmp.npz"
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=$TAG REFERENCE_ONLY=1
cd graph_pipeline
CUDA_VISIBLE_DEVICES="" bash ../scripts/one_off/_gated_run.sh 70 direct-atom-graph "$PY" s05_graph.py --k 50 --graph-types snn_jaccard
CUDA_VISIBLE_DEVICES="" bash ../scripts/one_off/_gated_run.sh 65 direct-atom-leiden "$PY" s06_leiden.py
echo "Lane B graph + Leiden done ($TAG) $(date -Is)"
