#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 SETTLE_S=60
exec >> v2_data/logs/direct_atom_spatial_sketch.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 15 direct-atom-spatial-sketch-prepare "$PY" \
  scripts/one_off/direct_atom_spatial_countsketch.py prepare
bash scripts/one_off/_gated_run.sh 55 direct-atom-spatial-sketch /usr/bin/bash \
  scripts/one_off/_execute_direct_atom_spatial_sketch_workers.sh
