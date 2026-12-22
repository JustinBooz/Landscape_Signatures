#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 SETTLE_S=15
cd "$R"
"$R/scripts/one_off/_gated_run.sh" 45 f3-landscape-prepare "$PY" scripts/one_off/f3_landscape_anchor.py prepare
for arm in iso rec lo; do
  "$R/scripts/one_off/_gated_run.sh" 70 "f3-landscape-$arm" env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$PY" scripts/one_off/f3_landscape_anchor.py derive --arm "$arm"
done
