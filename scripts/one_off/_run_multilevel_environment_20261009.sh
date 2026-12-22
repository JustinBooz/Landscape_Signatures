#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while [ ! -f /media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/aggregate.done.json ]; do
  if ! systemctl --user is-active --quiet multilevel-atlas-update-v2-20261009; then echo 'Aggregation unavailable'; exit 1; fi
  sleep 30
done
exec bash scripts/one_off/_gated_run.sh 16 multilevel-environment /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/multilevel_environment_associations_20261009.py
