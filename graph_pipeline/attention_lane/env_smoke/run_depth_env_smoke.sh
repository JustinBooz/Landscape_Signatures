#!/usr/bin/env bash
# MoGe-3 env smoke wrapper: every cache on DISK_2, GPU 1 (RTX 4090) only, nice 10, <= 6 threads.
#   bash run_depth_env_smoke.sh gpu    # frames 19,31 on GPU 1 (user 2026-09-21: "run it next to the aim and vjepa2 fits")
#   bash run_depth_env_smoke.sh cpu    # frame 19, refine_steps=0 path + the refine probe (records the Triton failure)
#   bash run_depth_env_smoke.sh timing # per-call times; 3600 vs 1369 (=518 px) tokens (after gpu)
#   bash run_depth_env_smoke.sh freeze # pip freeze + conda explicit list of the env
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV=/media/jubooz/DISK_2/conda_envs/depth_metric
C=/media/jubooz/DISK_2/depth_metric_cache
mkdir -p "$C/triton" "$C/inductor" "$C/torch" "$C/flex_gemm" /media/jubooz/DISK_2/tmp
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME="$C/torch" TMPDIR=/media/jubooz/DISK_2/tmp
export TRITON_CACHE_DIR="$C/triton" TORCHINDUCTOR_CACHE_DIR="$C/inductor"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$C/flex_gemm/autotune_cache.json"
export PIP_CACHE_DIR=/media/jubooz/DISK_2/pip_cache
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
MODE="${1:-gpu}"
case "$MODE" in
  gpu)
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
    nvidia-smi -i 1 --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
    nice -n 10 "$ENV/bin/python" "$HERE/depth_env_smoke.py" --device cuda --frames 19,31 --threads 6 \
      2>&1 | tee "$HERE/depth_env_smoke_gpu.log"
    ;;
  timing)
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
    nvidia-smi -i 1 --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
    nice -n 10 "$ENV/bin/python" "$HERE/moge3_timing_probe.py" 2>&1 | tee "$HERE/moge3_timing_probe_gpu.log"
    ;;
  cpu)
    export CUDA_VISIBLE_DEVICES=
    nice -n 10 "$ENV/bin/python" "$HERE/depth_env_smoke.py" --device cpu --frames 19 --threads 6 --no-timing \
      2>&1 | tee "$HERE/depth_env_smoke_cpu.log"
    ;;
  freeze)
    "$ENV/bin/python" -m pip freeze > "$HERE/depth_metric_pip_freeze.txt"
    "$ENV/bin/python" -m pip check > "$HERE/depth_metric_pip_check.txt" 2>&1 || true
    conda list -p "$ENV" --explicit > "$HERE/depth_metric_conda_explicit.txt"
    ;;
  *) echo "usage: $0 gpu|timing|cpu|freeze" >&2; exit 2 ;;
esac
