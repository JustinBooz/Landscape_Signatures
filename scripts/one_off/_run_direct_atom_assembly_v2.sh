#!/usr/bin/env bash
# Terminal assembly for the direct-token tag, gated on ARTIFACTS only (never on a unit's lifetime):
# waits for the cross-paradigm (s07h) and soft-mixture (s09c) outputs from the floored relaunch, then
# runs the nuisance control (s11b) and step 14 with its gates. Each tolerated and logged.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 SETTLE_S=60 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1 CLUSTER_MIN_SIZE=100 SOFTMIX_KREF_FLOOR=100
exec >> v2_data/logs/direct_atom_post_leiden.log 2>&1
OUT=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
echo "assembly waiter v2 start $(date -Is)"
while [[ ! -s $OUT/cross_paradigm_support.parquet || ! -s $OUT/softmix_pointwise_sketch2048_atomtoken_exact.parquet ]]; do sleep 120; done
echo "assembly waiter v2: paradigm outputs present $(date -Is)"
cd graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
if bash ../scripts/one_off/_gated_run.sh 40 direct-atom-s11b "$PY" -m s11b_nuisance_control; then echo "s11b done $(date -Is)"; else echo "s11b FAILED rc=$? $(date -Is)"; fi
if bash ../scripts/one_off/_gated_run.sh 40 direct-atom-14 "$PY" run_pipeline.py --only 14; then echo "step 14 done $(date -Is)"; else echo "step 14 FAILED rc=$? $(date -Is)"; fi
echo "assembly waiter done $(date -Is)"
