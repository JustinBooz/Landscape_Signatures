#!/bin/bash
# spatial3d_cu128: the 5090-capable (sm_120) twin of spatial3d. torch 2.8.0+cu128 pip wheels; spconv-cu126 (no cu128 wheel exists
# — relies on PTX forward-compat, tested below); torch-scatter pyg wheel (source-build fallback); flash-attn wheel (fallback: no-flash path).
set -x
source /home/jubooz/anaconda3/etc/profile.d/conda.sh; unset CUDA_PATH
conda env remove -n spatial3d_cu128 -y 2>/dev/null
conda create -n spatial3d_cu128 -y python=3.10 pip ninja || exit 1
conda activate spatial3d_cu128
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
python -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.get_arch_list())"
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html || { conda install -y -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev && FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.9;12.0" pip install --no-build-isolation torch-scatter; }
pip install spconv-cu126 timm addict scipy psutil huggingface_hub einops natsort "numpy<2.1" "laspy[lazrs]" pyarrow pandas scikit-learn
for w in \
 "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl" \
 "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" ; do
  pip install "$w" && break
done
python -c "import flash_attn;print('flash_attn',flash_attn.__version__)" || echo NO_FLASH
python -c "import torch_scatter, spconv; print('scatter+spconv import ok', spconv.__version__)"
echo BUILD_DONE
