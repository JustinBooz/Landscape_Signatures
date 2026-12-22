#!/usr/bin/env bash
# Complete the formerly unbuilt geographic handoff without touching running visual jobs.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$R/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTHONPATH=$R/graph_pipeline
exec >> "$R/v2_data/logs/mlaxes_20261002_geographic_continuation.log" 2>&1
echo "[geographic continuation $(date '+%m-%d %H:%M:%S')] WAIT verified full visual production receipt"
until [ -f "$OUT/receipts/visual_fit.done.json" ]; do sleep 30; done
cd "$R/graph_pipeline"
"$PY" -m explanatory_axes.multilevel.cli verify visual_fit --gen mlaxes_20261002
bash "$R/scripts/one_off/_gpu_slot.sh" any mlaxes-geographic-production bash -c '
  set -euo pipefail
  cd /home/jubooz/landscape_signatures/graph_pipeline
  export SETTLE_S=5
  taskset -c 8-15 bash ../scripts/one_off/_gated_run.sh 4 mlaxes-geographic-driver-check \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m explanatory_axes.multilevel.certify_geography
  export SETTLE_S=300
  taskset -c 8-15 bash ../scripts/one_off/_gated_run.sh 48 mlaxes-geographic-production \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m explanatory_axes.multilevel.cli geographic_fit \
      --gen mlaxes_20261002 --device cuda --card "$MLAXES_CARD" --threads 8
'
"$PY" -m explanatory_axes.multilevel.cli verify geographic_fit --gen mlaxes_20261002
echo 0 > "$OUT/rc/geographic_fit.rc"
echo "[geographic continuation $(date '+%m-%d %H:%M:%S')] training/selection complete; final replication and held-out confirmation still required"
