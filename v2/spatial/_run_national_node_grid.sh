#!/bin/bash
# National far-level node grid (user ruling 2026-09-05 15:36: approved, "run after the patch lane" — the patch
# lane's GPU work landed 09-12; launched 2026-09-13 by the takeover session). 2,824 nodes (4 km grid, inhabited
# cells), levels 5..13 via the grid-shared ladder, Utonia, cycle 2024, bf16, 300k-voxel budget; ~1.5 GPU-h.
# Outputs v2/spatial/embed/utonia_c2024_L{5..13}_r*_national_nodes.npz (per level; resumable — a level with its
# npz present is skipped). GPU 0 (5090) -> env spatial3d_cu128.
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${GPU:-0}; ENV=spatial3d; [ "$GPU" = "0" ] && ENV=spatial3d_cu128
PY=/home/jubooz/anaconda3/envs/$ENV/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial || exit 1
echo "=== $(date '+%F %T') national node grid start (GPU $GPU, env $ENV)"
CUDA_VISIBLE_DEVICES=$GPU $PY encode_ladder.py --nodes euler/national_nodes_4km.csv --encoder utonia --cycle 2024 --levels 5,6,7,8,9,10,11,12,13 --tag _national_nodes 2>&1 | /usr/bin/grep -vE 'Warning|warn'
rc=${PIPESTATUS[0]}
echo "=== $(date '+%F %T') NODE_GRID_END rc=$rc"
exit $rc
