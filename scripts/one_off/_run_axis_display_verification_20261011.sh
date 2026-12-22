#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
AXIS_PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while systemctl --user is-active --quiet axis-display-package-20261011.service; do
  sleep 15
done
# Successful transient units may already be unloaded. The verifier itself
# requires the complete final manifest and rejects every incomplete payload.
exec /bin/bash scripts/one_off/_gated_run.sh 20 axis-display-verification-20261011 \
  "$AXIS_PY" -u scripts/one_off/verify_multilevel_axis_display_20261011.py
