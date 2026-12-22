#!/usr/bin/env bash
# Paired pilot extraction (Goal 8 stage 2): 1,000 photographs × 6 arms through ViT-L + DINO.txt head on the 5090 (PCI 0).
# Resumable by ledger (finished uids are skipped). attention_pass env; caches on DISK_2; store on DISK_2.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline/attention_lane
C=/media/jubooz/DISK_2/depth_metric_cache; LOG=/home/jubooz/landscape_signatures/v2_data/logs/attention_pilot.log
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
echo "pilot extract start $(date -Is)" >> "$LOG"
/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python paired_pilot.py extract >> "$LOG" 2>&1 && echo "pilot extract done $(date -Is)" >> "$LOG" || echo "pilot extract FAILED $(date -Is)" >> "$LOG"
