#!/bin/bash
set -euo pipefail
# wait until the big download is done so we don't contend for the capped link
while systemctl --user is-active aim-dl2 >/dev/null 2>&1; do sleep 30; done
D=/home/jubooz/.cache/torch/hub/checkpoints
for f in aim_600m_2bimgs_attnprobe_backbone.pth aim_600m_2bimgs_attnprobe_head_best_layers.pth; do
  [ -s "$D/$f" ] || curl -sL --fail --retry 5 -o "$D/$f" "https://huggingface.co/apple/AIM/resolve/main/$f"
  echo "$f -> $(stat -c '%s' $D/$f) bytes"
done
