#!/usr/bin/env bash
# 1,024-direction decile photographs in parallel (user 2026-09-26 18:4x "increase workers"): waits for the
# selection artifact, retires the sequential driver, runs PHOTOS_WORKERS archive-pass workers (disjoint
# archive subsets, per-worker progress, per-photo records), then assembles the pages.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 SETTLE_S=30 CUDA_VISIBLE_DEVICES=""
export TOKEN_SCORES_WORKERS=3 TOKEN_SCORES_R=1024 TOKEN_SCORES_OUT=token_scores_r1024 TOKEN_SCORES_STORE=/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925 DIRECTION_ATLAS_OUT=direction_atlas_r1024
export PHOTOS_WORKERS=${PHOTOS_WORKERS:-6}
exec >> v2_data/logs/sparse_atom_direction_atlas_1024.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
SEL=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/direction_atlas_r1024/photos/selection.json
echo "parallel photos driver armed $(date -Is), workers $PHOTOS_WORKERS"
until [[ -s $SEL ]] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$SEL'))['complete'] else 1)"; do sleep 30; done
systemctl --user stop sparse-atom-direction-atlas-1024-c-20260926 2>/dev/null || true
echo "selection present; sequential driver retired; starting $PHOTOS_WORKERS archive workers $(date -Is)"
pids=()
for i in $(seq 0 $((PHOTOS_WORKERS-1))); do
  PHOTOS_WORKER=$i bash scripts/one_off/_gated_run.sh 8 direction-atlas-1024-photos-w$i "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-render &
  pids+=("$!"); sleep 20
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[[ $rc -eq 0 ]] || { echo "FAILED: an archive worker exited non-zero $(date -Is)"; exit 1; }
echo "archive workers done $(date -Is)"
bash scripts/one_off/_gated_run.sh 8 direction-atlas-1024-photos-pages "$PY" scripts/one_off/sparse_atom_direction_atlas.py photos-pages || { echo "FAILED photos-pages $(date -Is)"; exit 1; }
echo "1024-direction atlas complete $(date -Is)"
