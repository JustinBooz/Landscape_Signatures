#!/bin/bash
# Stage-0 spike for the frozen-encoder spatial leg (design §2A). Sequential, GPU 1 (4090; GPU 0 belongs to the campaign).
# Voxel alignment: Utonia base grid 0.01 -> scale 0.05 = 0.2 m voxel; Sonata/Concerto base grid 0.02 -> scale 0.1 = 0.2 m.
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
PY=/home/jubooz/anaconda3/envs/spatial3d/bin/python
run() { echo "=== $(date '+%F %T') $*"; $PY encode_scenes.py "$@" 2>&1 | /usr/bin/grep -v Warning; }
run --encoder utonia   --cycle 2024 --radius 100 --scales 0.05
run --encoder sonata   --cycle 2024 --radius 100 --scales 0.1
run --encoder concerto --cycle 2024 --radius 100 --scales 0.1
run --encoder concerto --cycle 2024 --radius 100 --scales 0.1 --variant concerto_large_outdoor --tag _outdoor
run --encoder utonia   --cycle 2018 --radius 100 --scales 0.05
run --encoder utonia   --cycle 2024 --radius 100 --scales 0.02,0.1,0.2
run --encoder utonia   --cycle 2024 --radius 50  --scales 0.05
run --encoder utonia   --cycle 2024 --radius 200 --scales 0.05
echo "=== SPIKE_DONE $(date '+%F %T')"
