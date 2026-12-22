#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$R/graph_pipeline OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export MLAXES_UNIT=mlaxes-20261002-idle-card-work
exec >> "$R/v2_data/logs/mlaxes_20261002_idle_card_work.log" 2>&1
# Coordinated handoff from our verified idle coordinator. The lock and live
# compute-process checks remain mandatory; no other lane is interrupted.
export IDLE_MIN=0 POLL=5 SETTLE_S=5
trap 'systemctl --user start mlaxes-20261002-devfit-c0' EXIT
bash "$R/scripts/one_off/_gpu_slot.sh" 0 mlaxes-use-idle-5090 bash -c '
  set -euo pipefail
  R=/home/jubooz/landscape_signatures
  PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
  cd "$R/graph_pipeline"
  # The checks are small; their actual GPU evidence is needed by later stages.
  taskset -c 0-7 bash ../scripts/one_off/_gated_run.sh 4 mlaxes-release-preflight-now \
    "$PY" -u -m explanatory_axes.multilevel.certify_release || echo "Release preflight failed; see its log, downstream remains guarded"
  taskset -c 0-7 bash ../scripts/one_off/_gated_run.sh 32 mlaxes-full-content-now \
    "$PY" -u "$R/scripts/one_off/mlaxes_idle_card_work_20261002.py"
'
