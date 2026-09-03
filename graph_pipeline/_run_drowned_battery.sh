#!/bin/bash
# Drowned-archipelago battery (T2): full-scale sweep, CPU-only by harness design.
# Launch: systemd-run --user --unit=drowned-batt -p ManagedOOMPreference=avoid \
#           bash /home/jubooz/landscape_signatures/graph_pipeline/_run_drowned_battery.sh
set -euo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
exec > drowned_battery.log 2>&1
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
nice -n 10 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python synthetic_validation.py \
  --scale full --dim 512 \
  --datasets drowned_t025,drowned_t050,drowned_t100,drowned_t200,drowned_t400,drowned_t800 \
  --report-suffix drowned
echo "DROWNED_BATTERY_DONE rc=0"
