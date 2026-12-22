#!/usr/bin/env bash
# Prioritize the exact-population axis control, then launch full-data geometry.
set -euo pipefail
cd /home/jubooz/landscape_signatures
MARKER=graph_pipeline/outputs_v2_vitl_regionfirst_geometry/matched_axis_comparison_20260925/complete.json
SERVICE=region-first-matched-axis-20260925.service
while [ ! -s "$MARKER" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "Matched axis analysis ended without comparison: $state" >&2; exit 1 ;;
  esac
done
exec /usr/bin/bash scripts/one_off/_run_region_first_full_geometry_after_axes_20260924.sh
