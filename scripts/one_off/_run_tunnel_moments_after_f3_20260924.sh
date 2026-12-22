#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$R"
for unit in tunnel-filtered-reconstruction-20260924.service f3-landscape-recovery-20260924.service; do
  while :; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
  done
  test "$(systemctl --user show "$unit" -p Result --value)" = success
done
"$PY" scripts/one_off/prepare_tunnel_filtered_geometry.py
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=15
bash scripts/one_off/_gated_run.sh 70 tunnel-axis-bundle "$PY" scripts/one_off/prepare_tunnel_explanatory_bundle.py
cd "$GP"
bash "$R/scripts/one_off/_gated_run.sh" 70 tunnel-axis-moments "$PY" -m explanatory_axes.cli stats \
  --out "$GP/outputs_v2_vitl_tunnel/explanatory_axes_20260924" --chunk 4096 --checkpoint-chunks 128
cd "$R"
"$PY" scripts/one_off/f3_landscape_coverage.py --arm iso
"$PY" scripts/one_off/f3_landscape_coverage.py --arm rec
