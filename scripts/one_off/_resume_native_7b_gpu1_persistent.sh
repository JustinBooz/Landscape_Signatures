#!/usr/bin/bash
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
RUN=$REPO/scripts/one_off/native_7b_region_discovery.py
GPU=$REPO/scripts/one_off/gpu_native_region_runner.py
PARENT=vitl-discovery-resume.service
RECEIPT=$REPO/graph_pipeline/outputs_v2_vitl/content_regions_native_P_20260922/compare.done.json
export PLACE_UNITS=partition PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310
cd "$REPO/graph_pipeline"
exec >> "$REPO/v2_data/logs/native_7b_discovery_resume_20260923.log" 2>&1
printf '%s WAIT for completed ViT-L comparison\n' "$(date -Iseconds)"
while :; do
  state=$(systemctl --user show "$PARENT" --property=ActiveState --value)
  result=$(systemctl --user show "$PARENT" --property=Result --value)
  status=$(systemctl --user show "$PARENT" --property=ExecMainStatus --value)
  if [ "$state" = failed ] || { [ "$state" = inactive ] && [ "$result" != success ]; }; then
    echo 'BLOCKED: predecessor failed'; exit 1
  fi
  if [ "$state" = inactive ] && [ "$result" = success ] && [ "$status" = 0 ]; then
    if [ ! -f "$RECEIPT" ]; then echo 'BLOCKED: ViT-L comparison receipt missing'; exit 1; fi
    break
  fi
  if [ -z "$state" ]; then echo 'BLOCKED: predecessor status unavailable'; exit 1; fi
  sleep 60
done
"$PY" "$RUN" preflight
for stage in battery fields; do
  bash "$REPO/scripts/one_off/_gated_run.sh" 60 "7b-native-$stage" nice -n 10 "$PY" "$RUN" "$stage"
done
bash "$REPO/scripts/one_off/_gated_run.sh" 60 7b-native-regions-gpu nice -n 10 "$PY" "$GPU" 7b regions --gpu 0
for stage in persist compare; do
  bash "$REPO/scripts/one_off/_gated_run.sh" 60 "7b-native-$stage" nice -n 10 "$PY" "$RUN" "$stage"
done
systemctl --user disable vitl-discovery-resume.service native-7b-discovery-resume.service
