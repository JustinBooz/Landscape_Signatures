#!/usr/bin/env bash
# Bounded validation only; preserve the original smoke and never start production.
set -euo pipefail
R=/home/jubooz/landscape_signatures
A=$R/graph_pipeline/attention_lane
PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python
SM=${SG_SMOKE_ROOT:-$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/repair_smoke_v4}
C=/media/jubooz/DISK_2/depth_metric_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${SG_SMOKE_GPU:-0}
export HF_HOME=/media/jubooz/DISK_2/hf_cache HF_HUB_OFFLINE=1 TORCH_HOME=/home/jubooz/.cache/torch
export TMPDIR=/media/jubooz/DISK_2/tmp TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export FLEX_GEMM_AUTOTUNE_CACHE_PATH=$C/flex_gemm/autotune_cache.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
$PY "$A/scene_graph_pass.py" smoke --root "$SM" --shards 2 --smoke-ids 2,24,57,60,96,99,100,104,105,116,131,142
$PY "$A/scene_graph_words.py" reference --root "$SM"
$PY "$A/scene_graph_words.py" words --root "$SM"
$PY "$A/scene_graph_assemble.py" assemble --root "$SM"
if [ "${SG_CHECK_RESUME:-0}" = 1 ]; then
  echo "Checking unchanged extraction/reference/words/assembly resume"
  $PY "$A/scene_graph_pass.py" smoke --root "$SM" --shards 2 --smoke-ids 2,24,57,60,96,99,100,104,105,116,131,142
  $PY "$A/scene_graph_words.py" reference --root "$SM"
  $PY "$A/scene_graph_words.py" words --root "$SM"
  $PY "$A/scene_graph_assemble.py" assemble --root "$SM"
fi
$PY "$A/scene_graph_verify.py" --root "$SM" --scope smoke
$PY "$R/scripts/one_off/scene_graph_outline_example.py" --root "$SM" --scene 116
