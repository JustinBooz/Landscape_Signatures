#!/usr/bin/env bash
# 1,024-direction atlas, second launch (token scores complete 12:44): stats with slab column reads -> photos.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
export TOKEN_SCORES_WORKERS=3 TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925 DIRECTION_ATLAS_OUT=direction_atlas_r1024
exec >> v2_data/logs/sparse_atom_direction_atlas_1024.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "1024-direction atlas relaunch (slab reads) $(date -Is)"
$PY scripts/one_off/sparse_atom_direction_atlas.py battery
bash scripts/one_off/_gated_run.sh 30 direction-atlas-1024-stats "$PY" scripts/one_off/sparse_atom_direction_atlas.py stats
echo "direction atlas 1024 stats done $(date -Is)"
bash scripts/one_off/_gated_run.sh 20 direction-atlas-1024-photos-select "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-select
bash scripts/one_off/_gated_run.sh 20 direction-atlas-1024-photos-render "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-render
echo "1024-direction atlas complete $(date -Is)"
