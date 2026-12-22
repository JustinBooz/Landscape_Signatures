#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
C=/media/jubooz/DISK_2/depth_metric_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${SG_GALLERY_GPU:-0}
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch
export TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec /media/jubooz/DISK_2/conda_envs/attention_pass/bin/python "$R/scripts/one_off/run_mapped_gallery_scene_graphs_20260928.py" run
