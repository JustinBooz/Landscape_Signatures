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
wait_receipt moments.spectra
say 'WAIT targeted CPU/GPU implementation certification (fidelity and dependence only)'
until (cd "$R/graph_pipeline" && "$PY" -c 'from explanatory_axes.multilevel.certification import load_certifications; import sys; sys.exit(not {"fidelity_constraint","geographic_holdout_dependence"}.issubset(load_certifications()))'); do sleep 30; done
for STAGE in fidelity dependence; do
  if ! cli verify "$STAGE"; then
    say "RUN $STAGE (CPU cores 16-23, resumable)"
    if [ "$STAGE" = fidelity ]; then GATE=4; SETTLE=5; else GATE=56; SETTLE=300; fi
    (cd "$R/graph_pipeline" && CUDA_VISIBLE_DEVICES='' SETTLE_S=$SETTLE taskset -c 16-23 bash ../scripts/one_off/_gated_run.sh "$GATE" "mlaxes-$STAGE" \
      "$PY" -u -m explanatory_axes.multilevel.cli "$STAGE" --gen "$GEN" --device cpu --threads 8)
    cli verify "$STAGE"
    echo 0 > "$OUT/rc/$STAGE.rc"
  fi
done
wait_receipt development_fit
say 'RUN visual selection'
cli select --threads 4
cli verify select
say 'RUN selected full-training and half refits, then complete training-only axis rotations'
bash "$R/scripts/one_off/_gpu_slot.sh" any mlaxes-production-visual bash -c '
  cd /home/jubooz/landscape_signatures/graph_pipeline
  taskset -c 8-15 bash ../scripts/one_off/_gated_run.sh 32 mlaxes-production-visual \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m explanatory_axes.multilevel.cli production_fit \
  --gen mlaxes_20261002 --device cuda --card "$MLAXES_CARD" --threads 8'
cli verify production_fit
say 'VISUAL BRANCH COMPLETE. Geographic head screening/joint comparison must finish before final claims, calibration and test.'
