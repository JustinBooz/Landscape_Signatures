#!/usr/bin/env bash
# Paired pilot, post-extraction chain (Goal 8 stage 2): waits for the extraction receipt, then words -> measure -> moge -> photos -> report
# on the 4090 (PCI 1). attention_pass env; resumable by receipts.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline/attention_lane
C=/media/jubooz/DISK_2/depth_metric_cache; LOG=/home/jubooz/landscape_signatures/v2_data/logs/attention_pilot.log; R=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/pilot_paired_20260927
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while [ ! -f "$R/extract_complete.json" ]; do sleep 60; done
for stage in words measure moge photos report; do
  echo "pilot stage $stage start $(date -Is)" >> "$LOG"
  /media/jubooz/DISK_2/conda_envs/attention_pass/bin/python paired_pilot.py $stage >> "$LOG" 2>&1 || { echo "pilot stage $stage FAILED $(date -Is)" >> "$LOG"; exit 1; }
  echo "pilot stage $stage done $(date -Is)" >> "$LOG"
done
echo "PILOT CHAIN COMPLETE $(date -Is)" >> "$LOG"
