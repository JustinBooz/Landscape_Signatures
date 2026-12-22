#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
for id in $(seq 0 $(( ${TOKEN_SCORES_WORKERS:-8} - 1 ))); do
  "$PY" scripts/one_off/sparse_atom_token_scores.py worker --worker "$id" &
  pids+=("$!"); sleep 2
done
for p in "${pids[@]}"; do wait "$p"; done
trap - EXIT
"$PY" scripts/one_off/sparse_atom_token_scores.py finalize
