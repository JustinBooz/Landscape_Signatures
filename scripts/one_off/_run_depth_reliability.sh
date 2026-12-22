#!/usr/bin/bash
# _run_depth_reliability.sh: MoGe-3 refine-1 re-certification for the registered attention graph spatial index.
# Runs depth_reliability.py: geometry -> ours -> public -> report, then the speed bench. The registered target defaults
# to t1369_r1; an explicit DR_VARIANT may still be supplied for a comparison run.
#
# FULL RUN (the user starts it; the build session only ran the smoke):
#   systemd-run --user --unit=attention-depth-reliability --working-directory=/home/jubooz/landscape_signatures -p ManagedOOMPreference=avoid /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_gated_run.sh 10 attention-depth-reliability /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_run_depth_reliability.sh
# SMOKE (foreground; N images per subcommand into ours_smoke/ public_smoke/ summary_smoke.json):
#   DR_N=2 /usr/bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_run_depth_reliability.sh
#
# geometry: baukultur_vpr env, CPU (reads the v2 manifest's per-image FOV).
# ours, public: depth_metric env, MoGe-3 on GPU 1 ONLY (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 -> cuda:0);
#   the python refuses unless the visible card is the RTX 4090 with >= 10 GB free, and caps itself at 7 GB of VRAM.
# report: CPU. Every step is resumable per image (a finished image's json is skipped); set -e stops the chain on a
# failure and the next launch resumes where it stopped. nice 10, 6 threads, caches on DISK_2.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY_DM=/media/jubooz/DISK_2/conda_envs/depth_metric/bin/python
PY_BV=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
SCRIPT=$R/graph_pipeline/attention_lane/depth_reliability.py
N="${DR_N:-0}"
GPU="${DR_GPU:-1}"                        # physical GPU (PCI_BUS_ID order); 0 = 5090 on the user's 20:05:59 go
DR_VARIANT="${DR_VARIANT:-t1369_r1}"      # user correction 2026-09-22 10:53; waits for a free card (10:58)
if [ "$N" != "0" ]; then LOG=$R/v2_data/logs/depth_reliability_smoke.log; else LOG=$R/v2_data/logs/depth_reliability.log; fi
C=/media/jubooz/DISK_2/depth_metric_cache
mkdir -p "$C/triton" "$C/inductor" "$C/torch" "$C/flex_gemm" /media/jubooz/DISK_2/tmp "$(dirname "$LOG")"
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME="$C/torch" TMPDIR=/media/jubooz/DISK_2/tmp
export TRITON_CACHE_DIR="$C/triton" TORCHINDUCTOR_CACHE_DIR="$C/inductor"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$C/flex_gemm/autotune_cache.json"
export PIP_CACHE_DIR=/media/jubooz/DISK_2/pip_cache
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export DR_N="$N" DR_GPU="$GPU" DR_VARIANT
say() { echo "[depth-reliability-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
step() {  # step <name> <env: cpu|gpu> <python> <subcommand>
  local name=$1 dev=$2 py=$3 sub=$4 rc=0
  say "=== $name (DR_N=$N) ==="
  if [ "$dev" = gpu ]; then
    say "GPU $GPU before: $(nvidia-smi -i "$GPU" --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader)"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" nice -n 10 "$py" "$SCRIPT" "$sub" --device cuda:0 --threads 6 \
      2>&1 | tee -a "$LOG" || rc=$?
    say "GPU $GPU after: $(nvidia-smi -i "$GPU" --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader)"
  else
    CUDA_VISIBLE_DEVICES= nice -n 10 "$py" "$SCRIPT" "$sub" --threads 6 2>&1 | tee -a "$LOG" || rc=$?
  fi
  say "$name rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"
}
step geometry cpu "$PY_BV" geometry
step ours gpu "$PY_DM" ours
step public gpu "$PY_DM" public
step report cpu "$PY_DM" report
if [ "$N" = "0" ]; then
  say "=== refine-1 runtime remeasurement (DR_VARIANT=$DR_VARIANT) ==="
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" nice -n 10 "$PY_DM" \
    "$R/graph_pipeline/attention_lane/moge3_speed_bench.py" 2>&1 | tee -a "$LOG"
fi
say "=== ALL DONE ==="
