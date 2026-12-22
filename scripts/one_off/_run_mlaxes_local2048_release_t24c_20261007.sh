#!/usr/bin/env bash
# Local 2048 release supervisor, 24 h tranche (user 2026-10-07 13:09). Same sequence and certification steps as
# _run_mlaxes_local2048_release_20261007.sh (Codex); differences: the tranche runner (mlaxes_local2048_stage_t24_20261007.py),
# 16 threads, MLAXES_GEO_HOURS=48 (a resource tranche sized so the budget never interrupts the planned ~20 h stage; the
# scientific tranche is the adapter's), and this log. Launched with ManagedOOMPreference=avoid; the sidecar is the OOM victim.
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$PWD/graph_pipeline
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 SETTLE_S=5
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16 MLAXES_THREADS=16
export GEO_LARGE_LOCAL=1
export GEO_LARGE_RESULT_ROOTS=/media/jubooz/Data_1/cloud_axis_structure_20261006/cloud_recovery_h4wyfp8p2yx8dn/fine_20261006:/media/jubooz/Data_1/cloud_axis_structure_20261005
export MLAXES_GEO_HOURS=48
export MLAXES_TRANCHE_JOINT=none
export MLAXES_GEO_STORAGE_RESERVE_GIB=20   # release bulk redirected to DISK_1/Data_1 (17:13); EXTERNAL_1 holds only records
export MLAXES_TWO_COMPONENT=1          # two-component release instrument (user 16:32); adapter mlaxes_local2048_two_component_20261007.py          # bounded analysis of available candidates (user 15:58); joint trials deferred
unset MLAXES_GEO_CLOUD_CONFIG
"$PY" -m explanatory_axes.multilevel.certify_release --verify
bash scripts/one_off/_gated_run.sh 8 mlaxes-local2048-geography-cert "$PY" -m explanatory_axes.multilevel.certify_geography
for stage in geographic_fit production_fit calibrate final_test freeze corpus_score place_estimates local_extensions characterize report; do
  "$PY" -m explanatory_axes.multilevel.certify_release --verify
  echo "[$(date -Iseconds)] START $stage"
  bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-$stage" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py "$stage"
  echo "[$(date -Iseconds)] COMPLETE $stage"
done
echo "[$(date -Iseconds)] RELEASE SEQUENCE COMPLETE"; touch /media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/RELEASE_COMPLETE.marker
