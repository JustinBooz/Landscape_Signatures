#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while systemctl --user is-active --quiet human-study-reviewed-geography-retry-20261014.service; do sleep 10; done
test -f outputs/human_study_20261001/image_discovery_reselection_20261014/REVIEWED_GEOGRAPHY.json
exec scripts/one_off/_gated_run.sh 8 human-study-reviewed-checks-20261014 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/human_study_reviewed_checks_20261014.py
