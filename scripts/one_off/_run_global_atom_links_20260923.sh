#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 SETTLE_S=5
exec bash scripts/one_off/_gated_run.sh 16 global-atom-scene-links /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/global_atom_scene_links.py run >> v2_data/logs/global_atom_scene_links_20260923.log 2>&1
