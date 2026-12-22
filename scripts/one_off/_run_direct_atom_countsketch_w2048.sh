#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 SETTLE_S=30 WIDTH=2048 CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/direct_atom_countsketch_w2048.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 10 countsketch-w2048-prepare "$PY" \
  scripts/one_off/direct_atom_spatial_countsketch_w.py prepare --width 2048
bash scripts/one_off/_gated_run.sh 40 countsketch-w2048 /usr/bin/bash \
  scripts/one_off/_execute_direct_atom_countsketch_w_workers.sh
echo "countsketch w2048 done $(date -Is)"
