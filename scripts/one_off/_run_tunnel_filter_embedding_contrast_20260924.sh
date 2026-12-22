#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
cd "$R"
while :; do
  state=$(systemctl --user show tunnel-filtered-reconstruction-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show tunnel-filtered-reconstruction-20260924.service -p Result --value)" = success
test -f graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/complete.json
SETTLE_S=15 bash scripts/one_off/_gated_run.sh 20 tunnel-embedding-contrast \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/check_tunnel_filter_embedding_contrast.py
