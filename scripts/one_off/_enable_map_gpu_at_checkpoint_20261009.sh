#!/bin/bash
set -euo pipefail
OUT=/media/jubooz/DISK_4/multilevel_maps_500m_20261009
while [ ! -f "$OUT/checkpoint.npz" ]; do
  systemctl --user is-active --quiet multilevel-maps-500m-20261009 || exit 1
  sleep 5
done
# Published checkpoint is atomically renamed; restart resumes that completed shard.
systemctl --user restart multilevel-maps-500m-20261009
printf 'GPU-enabled wrapper activated after first durable checkpoint.\n'
