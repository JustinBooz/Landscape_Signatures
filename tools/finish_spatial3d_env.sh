#!/bin/bash
set -x
source /home/jubooz/anaconda3/etc/profile.d/conda.sh; conda activate spatial3d; unset CUDA_PATH
python -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())" || exit 1
pip install --no-build-isolation torch-scatter -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
pip install spconv-cu124 einops natsort huggingface_hub timm addict scipy psutil
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" || echo FLASH_ATTN_WHEEL_FAILED
python -c "import flash_attn;print('flash_attn',flash_attn.__version__)" || echo NO_FLASH
pip install "laspy[lazrs]" pyarrow pandas scikit-learn
for p in sonata Concerto Utonia; do (cd $p && pip install --no-deps -e .); done
python -c "import sonata, concerto, utonia, spconv, torch_scatter; print('packages ok; spconv', spconv.__version__)"
echo BUILD_DONE
