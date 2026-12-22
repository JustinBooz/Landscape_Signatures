#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export MAP_OUTPUT=/media/jubooz/DISK_4/multilevel_maps_500m_20261009
export MAP_GRID_M=500
export MAP_INPUT_CACHE=/media/jubooz/DISK_4/multilevel_map_input_cache_20261009
export MAP_THREADS=16
export MAP_GPU_DEVICE=0,1
export LD_PRELOAD=/home/jubooz/anaconda3/envs/baukultur_vpr/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12
export MAP_SCORE_CACHE=/media/jubooz/DISK_4/human_study_options_20261009/model_cache
export OPENBLAS_NUM_THREADS=16
export OMP_NUM_THREADS=16
PYTHON=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PYTHON" -u -c 'import sys;sys.path.insert(0,"scripts/one_off");from update_multilevel_atlas_20261009 import aggregate,derive;aggregate();derive()'
"$PYTHON" -u scripts/one_off/verify_multilevel_atlas_20261009.py
"$PYTHON" -u scripts/one_off/export_multilevel_map_rasters_20261009.py
