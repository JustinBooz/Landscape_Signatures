#!/bin/bash
set -u
# Only the atlas example process started in this task. Always release the pause.
trap 'kill -CONT 619260 2>/dev/null || true' EXIT
for attempt in $(seq 1 40); do
  if ! kill -0 619260 2>/dev/null; then exit 0; fi
  next=$(/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -c 'import numpy as np;z=np.load("/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/checkpoint.npz");print(int(z["next"]))' 2>/dev/null || echo 0)
  if [ "$next" -ge 192 ] || ! systemctl --user is-active --quiet multilevel-atlas-update-v2-20261009; then exit 0; fi
  sleep 30
done
