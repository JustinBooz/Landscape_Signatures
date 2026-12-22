#!/usr/bin/env bash
# Scene-graph production extractor smoke: the first two shards of the U4E8 ledger, with MoGe r1, on the 5090 (PCI 0).
set -euo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline/attention_lane
C=/media/jubooz/DISK_2/depth_metric_cache; LOG=/home/jubooz/landscape_signatures/v2_data/logs/scene_graph_smoke.log
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
echo "smoke start $(date -Is)" >> "$LOG"
/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python scene_graph_pass.py smoke --shards 2 >> "$LOG" 2>&1 || { echo "smoke FAILED $(date -Is)" >> "$LOG"; exit 1; }
echo "smoke done $(date -Is)" >> "$LOG"
