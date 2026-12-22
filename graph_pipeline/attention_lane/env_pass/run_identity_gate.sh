#!/usr/bin/env bash
# Identity gate for the single-read attention-pass env. CPU ONLY (no GPU is made visible), nice 10, 6 threads, each
# step in its own transient scope capped at 12 GB (no swap on this machine). Caches on DISK_2; torch.hub reuses the
# dino.txt weight copies already in ~/.cache/torch/hub/checkpoints (nothing new is written to root).
#   bash run_identity_gate.sh [all|vitl|both|moge|compare]   # all four steps (or one), logs in env_pass/out/
#   bash run_identity_gate.sh freeze     # pip freeze / pip list / pip check / conda explicit of the new env
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW=/media/jubooz/DISK_2/conda_envs/attention_pass
DINOTXT=/home/jubooz/anaconda3/envs/dinotxt
DEPTH=/media/jubooz/DISK_2/conda_envs/depth_metric
C=/media/jubooz/DISK_2/depth_metric_cache
mkdir -p "$HERE/out" /media/jubooz/DISK_2/tmp/attention_pass_identity
export CUDA_VISIBLE_DEVICES= HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/jubooz/DISK_2/tmp
export TORCH_HOME=/home/jubooz/.cache/torch TRITON_CACHE_DIR="$C/triton" TORCHINDUCTOR_CACHE_DIR="$C/inductor"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$C/flex_gemm/autotune_cache.json" PIP_CACHE_DIR=/media/jubooz/DISK_2/pip_cache
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
capped(){ systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -p ManagedOOMPreference=avoid \
            nice -n 10 "$@"; }
step_vitl(){ capped "$DINOTXT/bin/python" "$HERE/identity_gate.py" vitl --tag dinotxt 2>&1 | tee "$HERE/out/vitl_dinotxt.log"; }
step_both(){ capped "$NEW/bin/python" "$HERE/identity_gate.py" both --tag attention_pass 2>&1 | tee "$HERE/out/both_attention_pass.log"; }
step_moge(){ capped "$DEPTH/bin/python" "$HERE/identity_gate.py" moge --tag depth_metric 2>&1 | tee "$HERE/out/moge_depth_metric.log"; }
step_compare(){ capped "$NEW/bin/python" "$HERE/identity_gate.py" compare 2>&1 | tee "$HERE/out/compare.log"; }
case "${1:-all}" in
  all) step_vitl; step_both; step_moge; step_compare ;;
  vitl) step_vitl ;;
  both) step_both ;;
  moge) step_moge ;;
  compare) step_compare ;;
  freeze)
    "$NEW/bin/python" -m pip freeze > "$HERE/attention_pass_pip_freeze.txt"
    "$NEW/bin/python" -m pip list --format=freeze > "$HERE/attention_pass_pip_list.txt" 2>/dev/null
    "$NEW/bin/python" -m pip check > "$HERE/attention_pass_pip_check.txt" 2>&1 || true
    conda list -p "$NEW" --explicit > "$HERE/attention_pass_conda_explicit.txt"
    ;;
  *) echo "usage: $0 [all|vitl|both|moge|compare|freeze]" >&2; exit 2 ;;
esac
