#!/usr/bin/env bash
# City substrate extraction, one card: _run_city_scene_graphs_20260929.sh <pci_card> <shard_range a:b>
set -euo pipefail
R=/home/jubooz/landscape_signatures; C=/media/jubooz/DISK_2/depth_metric_cache
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch
export TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $R/graph_pipeline/attention_lane
exec /media/jubooz/DISK_2/conda_envs/attention_pass/bin/python scene_graph_pass.py extract --root "$ROOTDIR" --rule U8E8 --shard-range "$2"
