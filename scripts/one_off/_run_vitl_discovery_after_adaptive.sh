#!/usr/bin/bash
# User 2026-09-22: separate ViT-L discovery, queued strictly after corrected adaptive baseline.
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
RUNNER=$REPO/scripts/one_off/vitl_region_discovery.py
PARENT=adaptive-fixedkey-20260922.service
RECEIPT=$REPO/graph_pipeline/outputs_v2_7b/content_regions_P_fixedkey_20260922/persist.done.json
export PLACE_UNITS=partition CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO/graph_pipeline"
exec >> "$REPO/v2_data/logs/vitl_discovery_20260922.log" 2>&1
printf '%s WAIT for %s and persistence receipt\n' "$(date -Iseconds)" "$PARENT"
while :; do
  state=$(systemctl --user show "$PARENT" --property=ActiveState --value)
  result=$(systemctl --user show "$PARENT" --property=Result --value)
  status=$(systemctl --user show "$PARENT" --property=ExecMainStatus --value)
  if [ "$state" = failed ] || { [ "$state" = inactive ] && [ "$result" != success ]; }; then
    echo "BLOCKED: predecessor failed; no ViT-L launch"; exit 1
  fi
  if [ "$state" = inactive ] && [ "$result" = success ] && [ "$status" = 0 ]; then
    if [ ! -f "$RECEIPT" ]; then echo 'BLOCKED: predecessor exited without persistence receipt'; exit 1; fi
    break
  fi
  if [ -z "$state" ]; then echo 'BLOCKED: predecessor status unavailable'; exit 1; fi
  sleep 60
done
"$PY" "$RUNNER" preflight
for stage in battery fields regions persist compare; do
  bash "$REPO/scripts/one_off/_gated_run.sh" 60 "vitl-native-$stage" nice -n 10 "$PY" "$RUNNER" "$stage"
done
printf '%s COMPLETE ViT-L discovery and post-discovery agreement\n' "$(date -Iseconds)"
