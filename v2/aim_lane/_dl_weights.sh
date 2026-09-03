#!/bin/bash
set -euo pipefail
D=/home/jubooz/.cache/torch/hub/checkpoints
cd "$D"
for f in aim_7b_5bimgs_attnprobe_backbone.pth aim_7b_5bimgs_attnprobe_head_best_layers.pth; do
  echo "=== $f ==="
  curl -L --fail --retry 5 --retry-delay 5 -C - \
    -o "$f" "https://huggingface.co/apple/AIM/resolve/main/$f"
done
echo "DL_DONE"
ls -la "$D"
