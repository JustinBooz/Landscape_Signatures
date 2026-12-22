#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
cd "$R"
while :; do
  state=$(systemctl --user show f3-landscape-recovery-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
result=$(systemctl --user show f3-landscape-recovery-20260924.service -p Result --value)
test "$result" = success || { echo "F3 fit recovery failed: $result"; exit 1; }
for arm in iso rec lo; do
  test -f "$R/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924/$arm/complete.json"
done
for name in post corpus photos; do
  systemctl --user reset-failed "f3-landscape-$name-20260924.service" 2>/dev/null || true
done
systemd-run --user --unit=f3-landscape-post-20260924 \
  --property=StandardOutput=append:$R/v2_data/logs/f3_landscape_post_20260924.log \
  --property=StandardError=inherit /bin/bash "$R/scripts/one_off/_run_f3_landscape_post_20260924.sh"
systemd-run --user --unit=f3-landscape-corpus-20260924 \
  --property=StandardOutput=append:$R/v2_data/logs/f3_landscape_corpus_20260924.log \
  --property=StandardError=inherit /bin/bash "$R/scripts/one_off/_run_f3_landscape_corpus_20260924.sh"
systemd-run --user --unit=f3-landscape-photos-20260924 \
  --property=StandardOutput=append:$R/v2_data/logs/f3_landscape_photos_20260924.log \
  --property=StandardError=inherit /bin/bash "$R/scripts/one_off/_run_f3_landscape_photos_20260924.sh"
