#!/usr/bin/env bash
# Authorized 2026-09-23: continue the certified DINO explanatory-axis instrument.
set -euo pipefail
cd /home/jubooz/landscape_signatures
exec 8>v2_data/.dino_axis_geometry_20260923.lock
flock -n 8
bash scripts/one_off/_run_dino_explanatory_axes.sh stats
bash scripts/one_off/_run_dino_explanatory_axes.sh fit
