#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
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
bash scripts/one_off/_run_iso_regions_20260924.sh tunnel
SETTLE_S=15 bash scripts/one_off/_gated_run.sh 50 tunnel-dense-ladder \
  "$PY" scripts/one_off/dense_region_ladder.py --map tunnel --workers 6 --null 20 --stage all
