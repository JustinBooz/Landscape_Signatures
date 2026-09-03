#!/usr/bin/env bash
# Start s04 kNN (7B) on the 5090 as soon as it is free — the first geometry step.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}')
while systemctl --user is-active --quiet v2core-aim; do sleep 120; done
while nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$G"; do
  echo "[s04-waiter] 5090 busy @ $(date -Is)"; sleep 300
done
echo "[s04-waiter] 5090 free @ $(date -Is) — starting s04 kNN (7b_v2, native4096)"
cd "$R/graph_pipeline"
exec env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 CUDA_VISIBLE_DEVICES="$G" \
  "$P" run_pipeline.py --only 4
