#!/usr/bin/env bash
# Whole-corpus characterization of the 256 exact directions: stats (all 15.9M images), then decile photographs.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/sparse_atom_direction_atlas.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 40 direction-atlas-stats "$PY" scripts/one_off/sparse_atom_direction_atlas.py stats
echo "direction atlas stats done $(date -Is)"
bash scripts/one_off/_gated_run.sh 20 direction-atlas-photos-select "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-select
bash scripts/one_off/_gated_run.sh 20 direction-atlas-photos-render "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-render
echo "direction atlas complete $(date -Is)"
