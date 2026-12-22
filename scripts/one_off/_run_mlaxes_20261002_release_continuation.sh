#!/usr/bin/env bash
# Freeze, confirm and score only the completed predecessor generation.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$R/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTHONPATH=$R/graph_pipeline
exec >> "$R/v2_data/logs/mlaxes_20261002_release_continuation.log" 2>&1
echo "[release $(date '+%m-%d %H:%M:%S')] WAIT geographic training/selection receipt"
until [ -f "$OUT/receipts/geographic_fit.done.json" ]; do sleep 30; done
cd "$R/graph_pipeline"
"$PY" -m explanatory_axes.multilevel.cli verify geographic_fit --gen mlaxes_20261002
bash "$R/scripts/one_off/_gpu_slot.sh" any mlaxes-frozen-release bash -c '
  set -euo pipefail
  cd /home/jubooz/landscape_signatures/graph_pipeline
  PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
  OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002
  export SETTLE_S=5
  taskset -c 8-15 bash ../scripts/one_off/_gated_run.sh 4 mlaxes-release-preflight \
    "$PY" -u -m explanatory_axes.multilevel.certify_release
  export SETTLE_S=300
  for stage in production_fit calibrate final_test freeze corpus_score place_estimates local_extensions characterize report; do
    "$PY" -m explanatory_axes.multilevel.certify_release --verify
    echo "[release $(date "+%m-%d %H:%M:%S")] RUN $stage"
    set +e
    taskset -c 8-15 bash ../scripts/one_off/_gated_run.sh 48 "mlaxes-release-$stage" \
      "$PY" -u -m explanatory_axes.multilevel.cli "$stage" --gen mlaxes_20261002 --device cuda --card "$MLAXES_CARD" --threads 8
    result=$?
    set -e
    echo "$result" > "$OUT/rc/$stage.rc"
    if [ "$result" -ne 0 ]; then
      echo "[release] STOP $stage exited $result; checkpoints preserved"
      exit "$result"
    fi
    "$PY" -m explanatory_axes.multilevel.cli verify "$stage" --gen mlaxes_20261002
  done
'
echo "[release $(date '+%m-%d %H:%M:%S')] Products written; scientific and incomplete-work statuses are in release/report/index.html"
