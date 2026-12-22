#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
MARKER=graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/complete.json
SERVICE=region-first-exterior-20260924.service
while [ ! -s "$MARKER" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "Region-first source ended without complete marker: $state" >&2; exit 1 ;;
  esac
done
export SETTLE_S=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
exec bash scripts/one_off/_gated_run.sh 8 region-first-cohort-audit \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/audit_region_first_cohort_distribution.py run
