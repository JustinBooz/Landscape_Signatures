#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
for unit in f3-landscape-anchor-20260924.service f3-landscape-post-20260924.service f3-landscape-corpus-20260924.service; do
  while :; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
  done
done
export SETTLE_S=300
exec bash scripts/one_off/_gated_run.sh 100 iso-geom-iso-recovery bash scripts/one_off/_run_isolated_geometry_20260924.sh iso full 0
