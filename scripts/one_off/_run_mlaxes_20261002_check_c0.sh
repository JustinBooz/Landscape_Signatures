#!/usr/bin/env bash
# Known-answer check on card 0 (RTX 5090) before beta = 0 fits run there (2026-10-02 17:15; certify on the target device).
# Runs on the smoke generation's store (its check receipt only; nothing upstream of other stages). Card through _gpu_slot.sh 0.
set -u
R=/home/jubooz/landscape_signatures; LOG=$R/v2_data/logs/mlaxes_20261002_check_c0.log
echo "[check-c0 $(date '+%m-%d %H:%M:%S')] requesting card 0" | tee -a "$LOG"
taskset -c 22-23 bash $R/scripts/one_off/_gpu_slot.sh 0 mlaxes-mlaxes_20261002-check-c0 bash -c '
  [ "${CUDA_VISIBLE_DEVICES:-}" = 0 ] && [ "${CUDA_DEVICE_ORDER:-}" = PCI_BUS_ID ] || exit 64
  export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
  nvidia-smi -i 0 --query-gpu=name,memory.used,memory.total --format=csv,noheader
  cd /home/jubooz/landscape_signatures/graph_pipeline && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m explanatory_axes.multilevel.cli \
    check --gen mlaxes_smoke --placeholder-amendments --device cuda --card 0 --threads 2 --rebuild' >> "$LOG" 2>&1
rc=$?; echo "[check-c0 $(date '+%m-%d %H:%M:%S')] rc=$rc (card released)" | tee -a "$LOG"; exit $rc
