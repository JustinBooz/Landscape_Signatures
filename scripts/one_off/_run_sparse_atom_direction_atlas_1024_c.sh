#!/usr/bin/env bash
# 1,024-direction atlas, third launch: stats resumes per direction (arrays persisted); up to 3 attempts on a crash.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
export TOKEN_SCORES_WORKERS=3 TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925 DIRECTION_ATLAS_OUT=direction_atlas_r1024
exec >> v2_data/logs/sparse_atom_direction_atlas_1024.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
echo "1024-direction atlas relaunch (per-direction resume) $(date -Is)"
for attempt in 1 2 3; do
  bash scripts/one_off/_gated_run.sh 30 direction-atlas-1024-stats "$PY" scripts/one_off/sparse_atom_direction_atlas.py stats && break
  echo "stats attempt $attempt FAILED rc=$? $(date -Is); retrying from the receipts"
done
[[ -s $G/direction_atlas_r1024/stats_complete.json ]] || { echo "FAILED stats after 3 attempts $(date -Is)"; exit 1; }
echo "direction atlas 1024 stats done $(date -Is)"
bash scripts/one_off/_gated_run.sh 20 direction-atlas-1024-photos-select "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-select || { echo "FAILED photos-select $(date -Is)"; exit 1; }
bash scripts/one_off/_gated_run.sh 20 direction-atlas-1024-photos-render "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-render || { echo "FAILED photos-render $(date -Is)"; exit 1; }
echo "1024-direction atlas complete $(date -Is)"
