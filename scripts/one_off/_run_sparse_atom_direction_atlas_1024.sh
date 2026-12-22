#!/usr/bin/env bash
# Extend the characterization to all 1,024 stored exact directions: token scores (DISK_3 store) -> atlas stats -> photos.
# Waits for the 256-direction atlas statistics so tonight's review material lands first.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
export TOKEN_SCORES_WORKERS=3 TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925 DIRECTION_ATLAS_OUT=direction_atlas_r1024
exec >> v2_data/logs/sparse_atom_direction_atlas_1024.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
while [[ ! -s $G/direction_atlas/stats_complete.json ]]; do sleep 120; done
# Leiden (CPU, ~35 GB, no mid-run checkpoint) runs alone: the 22:17 oom-kill came from sharing RAM with 8 scoring workers.
LABELS=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/leiden_sketch2048_atomtoken_exact_k50_snn_jaccard_res1.0_seed0.npy
while [[ ! -s $LABELS ]] && systemctl --user is-active --quiet direct-atom-leiden-only-20260925.service; do sleep 120; done
echo "1024-direction extension start $(date -Is)"
$PY scripts/one_off/sparse_atom_token_scores.py battery
bash scripts/one_off/_gated_run.sh 10 token-scores-1024-prepare "$PY" scripts/one_off/sparse_atom_token_scores.py prepare --fit $G/full_exact/rayleigh.npz
bash scripts/one_off/_gated_run.sh 60 token-scores-1024 /usr/bin/bash scripts/one_off/_execute_sparse_atom_token_score_workers.sh
echo "token scores 1024 done $(date -Is)"
$PY scripts/one_off/sparse_atom_direction_atlas.py battery
bash scripts/one_off/_gated_run.sh 45 direction-atlas-1024-stats "$PY" scripts/one_off/sparse_atom_direction_atlas.py stats
bash scripts/one_off/_gated_run.sh 20 direction-atlas-1024-photos-select "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-select
bash scripts/one_off/_gated_run.sh 20 direction-atlas-1024-photos-render "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-render
echo "1024-direction atlas complete $(date -Is)"
