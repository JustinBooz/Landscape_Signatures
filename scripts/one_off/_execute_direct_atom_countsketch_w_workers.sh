#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
WIDTH=${WIDTH:-2048}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
for id in 0 1 2 3 4 5 6 7; do
  "$PY" scripts/one_off/direct_atom_spatial_countsketch_w.py worker --width "$WIDTH" --worker "$id" &
  pids+=("$!"); sleep 2
done
for p in "${pids[@]}"; do wait "$p"; done
trap - EXIT
"$PY" scripts/one_off/direct_atom_spatial_countsketch_w.py finalize --width "$WIDTH"
