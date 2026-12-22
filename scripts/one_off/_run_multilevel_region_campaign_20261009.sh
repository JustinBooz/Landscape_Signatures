#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while [ ! -f /media/jubooz/DISK_4/multilevel_regions_20261009/READY.json ]; do
 if ! systemctl --user is-active --quiet multilevel-region-stage-20261009; then
  echo 'Staging stopped without verified READY.json'; exit 1
 fi
 sleep 20
done
export LD_PRELOAD=/home/jubooz/anaconda3/envs/baukultur_vpr/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export PYTHONFAULTHANDLER=1
exec bash scripts/one_off/_gated_run.sh 88 multilevel-region-campaign /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/campaign_multilevel_regions_20261009.py
