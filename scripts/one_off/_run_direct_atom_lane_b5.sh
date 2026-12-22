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
AUD=graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925
S2048=/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_w2048_20260925
S512=/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_20260925
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
while [[ ! -s $S2048/complete.json ]]; do sleep 30; done
# 1. panel audit of the new widths (CPU), then the mechanical rule
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 30 family-audit-2048 "$PY" scripts/one_off/direct_atom_candidate_family_audit.py add --family sketch2048 --sketch $S2048
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 30 family-audit-1024 "$PY" scripts/one_off/direct_atom_candidate_family_audit.py add --family sketch1024f --sketch $S2048 --fold 1024
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 10 family-audit-report "$PY" scripts/one_off/direct_atom_candidate_family_audit.py report
sel=$($PY - <<'PY'
import json
a=json.load(open('graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925/family_audit.json'))
s=a['selected_every_stratum'] or a['selected_overall']
assert s,'no family passes the registered rule'
print(s[0],s[1],'strict' if a['selected_every_stratum'] else 'overall')
PY
)
read -r FAMILY KSEL MODE <<<"$sel"
echo "rule selected family=$FAMILY K=$KSEL ($MODE) $(date -Is)"
case "$FAMILY" in
  sketch2048) SK=$S2048; FOLD=0;;
  sketch1024f) SK=$S2048; FOLD=1024;;
  sketch512) SK=$S512; FOLD=0;;
  *) echo "family $FAMILY has no full-corpus sketch"; exit 1;;
esac
if [[ "$FOLD" != 0 ]]; then echo "folded family selected: full-corpus folding not built; using the unfolded 2048 sketch (superset recall)"; fi
# 2. exhaustive sketch kNN: the 5090 (freed 13:56) starts at once; the 4090 joins when Lane A releases it
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 10 sketch-knn-prepare "$PY" scripts/one_off/direct_atom_sketch_knn.py prepare --sketch $SK
ND=$($PY -c "import json;print(json.load(open('$SKETCH_KNN_OUT/contract.json'))['units'][0])")
NQ=$($PY -c "import json;print(json.load(open('$SKETCH_KNN_OUT/contract.json'))['units'][1])")
QSPLIT=$((NQ*3/5))   # the 5090 is ~1.5x faster: query blocks 0:QSPLIT there, the rest on the 4090; disjoint blocks, no shared state
( retry sketch-knn-gpu0 0 "$PY" scripts/one_off/direct_atom_sketch_knn.py worker --sketch $SK --gpu 0 --units 0:$ND --qblocks 0:$QSPLIT ) & p0=$!
while systemctl --user is-active --quiet sparse-atom-lane-a-20260925.service && [[ ! -s $G/worker_gpu0_complete.json || ! -s $G/worker_gpu1_complete.json ]]; do sleep 60; done
retry sketch-knn-gpu1 1 "$PY" scripts/one_off/direct_atom_sketch_knn.py worker --sketch $SK --gpu 1 --units 0:$ND --qblocks $QSPLIT:$NQ
wait $p0
# any unit either card did not finish (e.g. a card was busy) is picked up here on the 4090
retry sketch-knn-gpu1-sweep 1 "$PY" scripts/one_off/direct_atom_sketch_knn.py worker --sketch $SK --gpu 1 --units 0:$ND
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 20 sketch-knn-finalize "$PY" scripts/one_off/direct_atom_sketch_knn.py finalize --sketch $SK
echo "sketch kNN done $(date -Is)"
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
