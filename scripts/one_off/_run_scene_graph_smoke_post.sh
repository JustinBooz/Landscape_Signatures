#!/usr/bin/env bash
# Scene-graph smoke, post-extraction: waits for the two smoke shard receipts, then reference -> words -> assemble -> verify on the smoke root (4090 for GPU stages).
set -euo pipefail
R=/home/jubooz/landscape_signatures; A=$R/graph_pipeline/attention_lane; PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python; LOG=$R/v2_data/logs/scene_graph_smoke.log
SM=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/smoke_v2
C=/media/jubooz/DISK_2/depth_metric_cache
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID
until grep -q "smoke done" "$LOG" 2>/dev/null && [ "$(ls $SM/store/*.receipt.json 2>/dev/null | wc -l)" -ge 2 ]; do sleep 30; done
for stage in "reference --root $SM" "words --root $SM"; do
  echo "smoke post $stage start $(date -Is)" >> "$LOG"
  CUDA_VISIBLE_DEVICES=1 $PY $A/scene_graph_words.py $stage >> "$LOG" 2>&1 || { echo "smoke post $stage FAILED $(date -Is)" >> "$LOG"; exit 1; }
done
echo "smoke post assemble start $(date -Is)" >> "$LOG"
CUDA_VISIBLE_DEVICES= $PY $A/scene_graph_assemble.py assemble --root $SM --rule U4E8 >> "$LOG" 2>&1 || { echo "smoke post assemble FAILED $(date -Is)" >> "$LOG"; exit 1; }
CUDA_VISIBLE_DEVICES= $PY $A/scene_graph_verify.py --root $SM --rule U4E8 --scope smoke >> "$LOG" 2>&1 || { echo "SMOKE VERIFY FAILED $(date -Is)" >> "$LOG"; exit 1; }
echo "SMOKE VERIFY PASS $(date -Is)" >> "$LOG"
echo "SMOKE POST COMPLETE $(date -Is)" >> "$LOG"
