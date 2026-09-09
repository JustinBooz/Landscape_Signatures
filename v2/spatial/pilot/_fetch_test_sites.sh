#!/bin/bash
# Maximum-extent test sites: local stacks (LiDAR 3x3, DSM 0.5 m 7x7, swissALTI3D 0.5 m 3x3 + 2 m 35x35) — GLO-30 comes from the national mosaic.
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial/pilot
for T in 2500-1117 2611-1266 2757-1260 2817-1186 2719-1081 2623-1096; do
  echo "=== $(date '+%F %T') site $T"
  $PY fetch_pilot_data.py --tile $T --no-glo 2>&1 | /usr/bin/grep -E 'planned|summary|converted|FAILED|DONE'
  $PY prep_rasters.py --tile $T --no-glo 2>&1 | /usr/bin/grep -E 'alti05|dsm05|alti2|DONE'
  $PY build_viewpoints.py --tile $T 2>&1 | /usr/bin/grep -E 'scenes|heading|wrote'
done
echo "=== SITES_DONE $(date '+%F %T')"
