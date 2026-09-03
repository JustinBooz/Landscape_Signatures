#!/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures/v2/aim_lane
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "### CONTRACT + BENCH ###"
$P aim_contract_bench.py
echo "### AIM EMBED probe_stl ###"
$P embed_probe.py aim probe_stl
echo "### AIM EMBED probe_cifar ###"
$P embed_probe.py aim probe_cifar
echo "### DINOv3 BENCH ###"
$P dino_bench.py
echo "### SCORE ###"
$P probe_score.py
echo "AIM_LANE_DONE"
