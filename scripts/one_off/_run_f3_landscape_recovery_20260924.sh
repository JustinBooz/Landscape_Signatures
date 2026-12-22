#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$R"
while :; do
  state=$(systemctl --user show iso-geom-iso-after-f3-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
while :; do
  state=$(systemctl --user show tunnel-filtered-reconstruction-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show tunnel-filtered-reconstruction-20260924.service -p Result --value)" = success
"$PY" scripts/one_off/prepare_tunnel_filtered_f3_generation.py
SETTLE_S=15 bash scripts/one_off/_gated_run.sh 45 f3-tunnel-prepare "$PY" scripts/one_off/f3_landscape_anchor.py prepare
SETTLE_S=15 bash scripts/one_off/_gated_run.sh 30 f3-tunnel-input-audit "$PY" scripts/one_off/audit_f3_landscape_inputs.py
bash scripts/one_off/_run_f3_landscape_anchor_20260924.sh
