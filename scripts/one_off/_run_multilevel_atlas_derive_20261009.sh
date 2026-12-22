#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while [ ! -f /media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/aggregate.done.json ]; do
  if ! systemctl --user is-active --quiet multilevel-atlas-update-v2-20261009; then
    echo 'Aggregation is not active and has no completion receipt'; exit 1
  fi
  sleep 30
done
exec bash scripts/one_off/_gated_run.sh 24 multilevel-atlas-derive /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -c 'import sys;sys.path.insert(0,"scripts/one_off");from update_multilevel_atlas_20261009 import derive;derive()'
