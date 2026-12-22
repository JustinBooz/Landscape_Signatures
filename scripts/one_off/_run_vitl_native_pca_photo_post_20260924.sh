#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
unit=vitl-content-native-pca-photo-fit-20260924.service
while :; do
  state=$(systemctl --user show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show "$unit" -p Result --value)" = success
fit=graph_pipeline/outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso/native_pca_photo_probe/complete.json
test -s "$fit"
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - "$fit" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['complete']
PY
SETTLE_S=10 bash scripts/one_off/_gated_run.sh 4 vitl-content-native-pca-cards \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/render_vitl_native_pca_photo_probe.py
