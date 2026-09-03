#!/bin/bash
# Build the spatial3d conda env (Utonia/Sonata/Concerto share one spec: py3.10, torch 2.5.0, cu124, spconv, torch-scatter).
set -x
unset CUDA_PATH
cd /home/jubooz/landscape_signatures/tools
source /home/jubooz/anaconda3/etc/profile.d/conda.sh
conda env remove -n spatial3d -y 2>/dev/null
conda env create -f spatial3d.yml -y || exit 1
conda activate spatial3d
python -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())"
# prebuilt flash-attn wheel (avoid the 40 min source build); fall back to no-flash if it fails
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" || echo "FLASH_ATTN_WHEEL_FAILED"
python -c "import flash_attn;print('flash_attn',flash_attn.__version__)" || echo "NO_FLASH"
pip install laspy[lazrs] pyarrow pandas scikit-learn
for p in sonata Concerto Utonia; do (cd $p && pip install --no-deps -e .) ; done
python -c "import sonata, concerto, utonia; print('packages ok')"
python -c "import spconv, torch_scatter; print('spconv', spconv.__version__)"
echo BUILD_DONE
