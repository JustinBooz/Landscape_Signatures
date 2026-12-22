#!/usr/bin/bash
# Wait on the authoritative fit service before scoring its saved basis.
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
FIT=f3-regionfirst-intact-fit-20260925.service
MARKER=$REPO/graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/iso/complete.json
cd "$REPO"
while [ ! -s "$MARKER" ]; do
  if ! systemctl --user is-active --quiet "$FIT"; then
    echo "F3 fit ended without complete marker" >&2
    exit 1
  fi
  sleep 45
done
exec /usr/bin/bash scripts/one_off/_gated_run.sh 30 f3-regionfirst-intact-photos \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/render_f3_regionfirst_intact_poles.py run
