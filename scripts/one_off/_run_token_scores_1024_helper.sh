#!/usr/bin/env bash
# Helper workers for the 1,024-direction token scores: the same script and contract as the running
# worker 0, a finer partition (27 ranges) whose ids 7 and 8 cover worker 0's tail (shards 525-676).
# Per-shard receipts + per-shard pole files make duplicate work benign (identical bytes) and let
# worker 0 reload what a helper finished; finalize reads only worker files 0-2, so helper pole files
# (worker_7/8_poles.json) are never merged. Gated on RAM: a worker at R=1024 holds ~31 GB.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 SETTLE_S=90 CUDA_VISIBLE_DEVICES=""
export TOKEN_SCORES_WORKERS=27 TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925
exec >> v2_data/logs/token_scores_1024_helper.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
id=$1
echo "helper $id start $(date -Is)"
bash scripts/one_off/_gated_run.sh 36 token-scores-1024-helper-$id "$PY" scripts/one_off/sparse_atom_token_scores.py worker --worker "$id"
echo "helper $id done $(date -Is)"
