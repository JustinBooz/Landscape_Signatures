#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while [ ! -f /media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1/neighborhood_geometry/DONE.json ]; do
 if systemctl --user is-failed --quiet study-national-geometry-20261007; then exit 1; fi
 sleep 15
done
exec bash scripts/one_off/_gated_run.sh 64 study-final-stack-20261007 bash scripts/one_off/_run_study_final_stack_20261007.sh
