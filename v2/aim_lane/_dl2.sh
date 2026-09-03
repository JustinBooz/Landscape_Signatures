#!/bin/bash
set -euo pipefail
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
D=/home/jubooz/.cache/torch/hub/checkpoints
$P /home/jubooz/landscape_signatures/v2/aim_lane/pardl.py \
  "https://huggingface.co/apple/AIM/resolve/main/aim_7b_5bimgs_attnprobe_backbone.pth" \
  "$D/aim_7b_5bimgs_attnprobe_backbone.pth" 8
$P /home/jubooz/landscape_signatures/v2/aim_lane/pardl.py \
  "https://huggingface.co/apple/AIM/resolve/main/aim_7b_5bimgs_attnprobe_head_best_layers.pth" \
  "$D/aim_7b_5bimgs_attnprobe_head_best_layers.pth" 4
echo "ALL_DL_DONE"
