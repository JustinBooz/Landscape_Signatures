#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
out=/media/jubooz/EXTERNAL_2/national_image_structure_20261014
py=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while [[ ! -f "$out/SCREEN_COMPLETE.json" ]]; do
  systemctl --user is-active --quiet national-image-discovery-index-20261014.service || {
    echo 'Discovery stopped without a complete screen receipt'; exit 1;
  }
  sleep 20
done
/usr/bin/bash scripts/one_off/_gated_run.sh 60 national-image-controls-20261014 \
  "$py" scripts/one_off/national_image_structure_controls_20261014.py
"$py" scripts/one_off/national_image_structure_audit_20261014.py > "$out/audit.log" 2>&1
"$py" scripts/one_off/national_image_structure_report_20261014.py select > "$out/selection.log" 2>&1
"$py" scripts/one_off/national_structure_photographs.py --out "$out" > "$out/photos.log" 2>&1
"$py" scripts/one_off/national_image_structure_report_20261014.py build > "$out/report.log" 2>&1
