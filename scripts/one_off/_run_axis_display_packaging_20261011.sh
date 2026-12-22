#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
AXIS_ROOT=/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011
AXIS_PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
for mode in observed predicted; do
  while [[ ! -f "$AXIS_ROOT/$mode/READY.json" ]]; do
    state=$(systemctl --user show axis-display-50m-20261011.service -p ActiveState --value)
    if [[ "$state" != active && "$state" != activating ]]; then
      echo "Builder is $state without $mode/READY.json; preserving all artifacts."
      exit 1
    fi
    sleep 15
  done
  /bin/bash scripts/one_off/_gated_run.sh 16 "axis-display-package-$mode-20261011" \
    "$AXIS_PY" -u scripts/one_off/package_multilevel_axis_display_20261011.py --mode "$mode" --workers 4
done
