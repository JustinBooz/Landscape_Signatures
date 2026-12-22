#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/leiden_meta_repair.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 45 leiden-meta-repair /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/leiden_meta_repair.py
echo "meta repair done $(date -Is)"
