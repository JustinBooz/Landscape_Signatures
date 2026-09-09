#!/bin/bash
# MAXIMUM-EXTENT TEST, field edition (2026-09-03). HELD until the user lifts the GPU hold.
# Per site: windows W1 (100 m) .. W4 (800 m) = field cells + scene reads + class pools; far levels L5..L13 via the grid-shared ladder.
# Plus the window-vs-disc measurement on Montreux (fp32 reference disc embeddings already exist) and one fp32 window run for the bf16 delta.
# GPU=1 -> 4090 (env spatial3d); GPU=0 -> 5090 (env spatial3d_cu128).
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${GPU:-1}; ENV=${ENV:-spatial3d}; [ "$GPU" = "0" ] && ENV=spatial3d_cu128
PY=/home/jubooz/anaconda3/envs/$ENV/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial
run() { echo "=== $(date '+%F %T') $*"; CUDA_VISIBLE_DEVICES=$GPU $PY "$@" 2>&1 | /usr/bin/grep -vE 'Warning|warn'; }
# 1. Montreux first: bf16 windows (the artefact) + fp32 windows (delta) + field analysis against the disc embeddings
run encode_windows.py --tile 2559-1142 --level 1
run encode_windows.py --tile 2559-1142 --level 1 --no-amp --tag _fp32
$PY field_analysis.py 'utonia_c2024_W1_r100_amp'
$PY field_analysis.py 'utonia_c2024_W1_r100_fp32'
# 2. All seven sites: W1..W4 windows + far ladder levels
for T in 2559-1142 2500-1117 2611-1266 2757-1260 2817-1186 2719-1081 2623-1096; do
  for L in 1 2 3 4; do run encode_windows.py --tile $T --level $L; done
  run encode_ladder.py --tile $T --encoder utonia --cycle 2024 --levels 5,6,7,8,9,10,11,12,13
done
$PY extent_analysis.py utonia 2024
echo "=== EXTENT_DONE $(date '+%F %T')"
