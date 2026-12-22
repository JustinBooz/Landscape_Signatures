#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
cd "$R"
while :; do
  state=$(systemctl --user show iso-geom-iso-after-f3-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show iso-geom-iso-after-f3-20260924.service -p Result --value)" = success
SETTLE_S=15 bash scripts/one_off/_gated_run.sh 60 tunnel-filtered-reconstruction \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/reconstruct_tunnel_filtered_vitl.py
