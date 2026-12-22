#!/usr/bin/env bash
# Receipt-gated continuation. No calibration/test access before the final claims bundle.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=mlaxes_20261002
OUT=$R/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002
LOG=$R/v2_data/logs/mlaxes_20261002_continuation.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
exec >> "$LOG" 2>&1
say(){ echo "[continuation $(date '+%m-%d %H:%M:%S')] $*"; }
cli(){ (cd "$R/graph_pipeline" && CUDA_VISIBLE_DEVICES='' "$PY" -u -m explanatory_axes.multilevel.cli "$@" --gen "$GEN"); }
wait_receipt(){
  say "WAIT verified $1 receipt"
  until [ -f "$OUT/receipts/$1.done.json" ]; do sleep 30; done
  cli verify "$1"
}
wait_receipt development_fit
say 'RUN visual selection'
cli select --threads 4
cli verify select
say 'RUN selected full-training and half refits, then complete training-only axis rotations'
bash "$R/scripts/one_off/_gpu_slot.sh" any mlaxes-production-visual bash -c '
  cd /home/jubooz/landscape_signatures/graph_pipeline
  taskset -c 8-15 bash ../scripts/one_off/_gated_run.sh 32 mlaxes-production-visual \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m explanatory_axes.multilevel.cli visual_fit \
  --gen mlaxes_20261002 --device cuda --card "$MLAXES_CARD" --threads 8'
cli verify visual_fit
say 'VISUAL BRANCH COMPLETE. Geographic head screening/joint comparison must finish before final claims, calibration and test.'
