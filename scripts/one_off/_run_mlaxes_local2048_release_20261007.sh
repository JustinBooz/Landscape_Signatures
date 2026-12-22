#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$PWD/graph_pipeline
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 SETTLE_S=5
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export GEO_LARGE_LOCAL=1
export GEO_LARGE_RESULT_ROOTS=/media/jubooz/Data_1/cloud_axis_structure_20261006/cloud_recovery_h4wyfp8p2yx8dn/fine_20261006:/media/jubooz/Data_1/cloud_axis_structure_20261005
export MLAXES_GEO_HOURS=24
unset MLAXES_GEO_CLOUD_CONFIG
while systemctl --user is-active --quiet mlaxes-release-preflight-2048-20261007.service; do sleep 10; done
"$PY" -m explanatory_axes.multilevel.certify_release --verify
bash scripts/one_off/_gated_run.sh 8 mlaxes-local2048-geography-cert "$PY" -m explanatory_axes.multilevel.certify_geography
for stage in geographic_fit production_fit calibrate final_test freeze corpus_score place_estimates local_extensions characterize report; do
  "$PY" -m explanatory_axes.multilevel.certify_release --verify
  echo "[$(date -Iseconds)] START $stage"
  bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-$stage" "$PY" -u scripts/one_off/mlaxes_local2048_stage_20261007.py "$stage"
  echo "[$(date -Iseconds)] COMPLETE $stage"
done
