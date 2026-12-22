#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
BASE=$R/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 SETTLE_S=10
cd "$R"
for arm in iso rec lo; do
  while [ ! -f "$BASE/$arm/complete.json" ]; do
    state=$(systemctl --user show f3-landscape-anchor-20260924.service -p ActiveState --value)
    case "$state" in active|activating) sleep 30;; *) echo "Fit receipt absent; producer state $state"; exit 1;; esac
  done
  "$R/scripts/one_off/_gated_run.sh" 8 "f3-landscape-corpus-$arm" "$PY" scripts/one_off/score_f3_landscape_corpus.py --arm "$arm"
done
