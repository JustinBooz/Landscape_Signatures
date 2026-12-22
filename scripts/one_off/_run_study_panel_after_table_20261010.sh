#!/bin/bash
# Run the panel selector on the 4090 once the national table build has finished successfully (Claude, 2026-10-10).
set -uo pipefail
cd /home/jubooz/landscape_signatures
U=study-panel-national-table-20261010.service
while systemctl --user is-active -q $U; do sleep 20; done
r=$(systemctl --user show $U -p Result --value)
[ "$r" = success ] && [ -f /media/jubooz/DISK_4/study_panel_20261010/national/TABLE.json ] || { echo "[$(date -Iseconds)] table build did not succeed ($r); selector not started"; exit 1; }
echo "[$(date -Iseconds)] table ready; selector starting"
exec /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u scripts/one_off/study_panel_selector_20261010.py
