#!/bin/bash
set -x
source /home/jubooz/anaconda3/etc/profile.d/conda.sh; conda activate spatial3d_cu128; unset CUDA_PATH
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html && python -c "import torch_scatter; print('scatter wheel ok')" && { echo SCATTER_DONE; exit 0; }
conda install -y -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-libraries-dev 2>&1 | tail -3
ls $CONDA_PREFIX/include/cusparse.h $CONDA_PREFIX/targets/x86_64-linux/include/cusparse.h 2>/dev/null
export CUDA_HOME=$CONDA_PREFIX FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.9;12.0" MAX_JOBS=8
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CONDA_PREFIX/include:$CPATH LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:$LIBRARY_PATH
pip install --no-build-isolation --no-cache-dir torch-scatter && python -c "import torch_scatter; print('scatter source build ok')" && echo SCATTER_DONE
