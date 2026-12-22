#!/usr/bin/env bash
# Re-certify corpus_pass.py after the MoGe t1369_r1 pin (CPU battery, 80 gates); the marker is rewritten on PASS.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline/attention_lane
LOG=/home/jubooz/landscape_signatures/v2_data/logs/attention_corpus_pass_battery.log
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/jubooz/DISK_2/tmp OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
echo "battery start $(date -Is)" >> "$LOG"
/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python corpus_pass.py battery >> "$LOG" 2>&1 && echo "battery done $(date -Is)" >> "$LOG" || echo "battery FAILED $(date -Is)" >> "$LOG"
