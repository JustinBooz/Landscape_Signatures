#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while [ ! -f /media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/derive.done.json ]; do
  if ! systemctl --user is-active --quiet multilevel-atlas-derive-20261009; then
    echo 'Map derivation stopped without a completion receipt'; exit 1
  fi
  sleep 30
done
bash scripts/one_off/_gated_run.sh 8 multilevel-map-verification /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/verify_multilevel_atlas_20261009.py
exec bash scripts/one_off/_gated_run.sh 8 multilevel-map-rasters /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/export_multilevel_map_rasters_20261009.py
