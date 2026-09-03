#!/bin/bash
set -uo pipefail
CK=/home/jubooz/.cache/torch/hub/checkpoints/aim_7b_5bimgs_attnprobe_backbone.pth
HD=/home/jubooz/.cache/torch/hub/checkpoints/aim_7b_5bimgs_attnprobe_head_best_layers.pth
EXP_CK=25786971033   # verified via content-length (24.01 GiB)
# wait for both lanes to drain (download must finish; GPU must be free of the dino job)
while systemctl --user is-active aim-dl2 >/dev/null 2>&1 || systemctl --user is-active aim-dino >/dev/null 2>&1; do
  sleep 30
done
# gate on ARTIFACTS, not markers (repo lesson: a marker can fire on a failed lane)
SZ=$(stat -c '%s' "$CK" 2>/dev/null || echo 0)
if [ "$SZ" -lt 25000000000 ]; then echo "ABORT: backbone incomplete ($SZ bytes)"; exit 1; fi
if [ ! -s "$HD" ]; then echo "ABORT: head checkpoint missing"; exit 1; fi
echo "gates OK: backbone=$SZ head=$(stat -c '%s' $HD)"
exec bash /home/jubooz/landscape_signatures/v2/aim_lane/_aim_run.sh
