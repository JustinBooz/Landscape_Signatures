#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export SETTLE_S=60 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
AX=$PWD/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/explanatory_axes_20260925
exec >> "$PWD/v2_data/logs/exterior_v1_axis_peers.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -f "$AX/semantic_k16.done.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-language-axes-20260925.service || { echo 'Language axis producer stopped';exit 1; }
  sleep 45
done
for peer in aim_v2 vjepa2_v2 vitl_v2; do
  bash scripts/one_off/_run_dino_explanatory_axes.sh peer --out "$AX" --peer "$peer" --rank 16 --peer-rows 100000
done
