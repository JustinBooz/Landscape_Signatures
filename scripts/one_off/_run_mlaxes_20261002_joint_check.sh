#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 SETTLE_S=5 PYTHONPATH=$PWD/graph_pipeline
bash scripts/one_off/_gpu_slot.sh 0 mlaxes-joint-check bash -c '
 taskset -c 18-21 bash scripts/one_off/_gated_run.sh 4 mlaxes-joint-check \
 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q graph_pipeline/explanatory_axes/multilevel/tests/test_joint.py \
 graph_pipeline/explanatory_axes/multilevel/tests/test_geo_heads.py --disable-warnings --maxfail=1 \
 --junitxml=v2_data/logs/mlaxes_20261002_joint_gpu.xml
' > v2_data/logs/mlaxes_20261002_joint_gpu.log 2>&1
