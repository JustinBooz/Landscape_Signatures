#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures/v2/aim_lane
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
$P embed_probe.py dinov3 probe_stl
$P embed_probe.py dinov3 probe_cifar
echo "DINO_EMBED_DONE"
