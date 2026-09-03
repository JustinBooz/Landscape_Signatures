#!/usr/bin/bash
set -u
R=/home/jubooz/landscape_signatures
L=$R/v2_data/logs/dinotxt_axes.log
say(){ echo "[frame-after $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "waiting for the running patch stage to exit"
while ps -eo args | /usr/bin/grep -q "[d]inotxt_bridge.py annotate-patches"; do sleep 30; done
say "patch stage done; starting FRAME-LEVEL (contrastive, orphan fixed)"
cd $R/graph_pipeline
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  /home/jubooz/anaconda3/envs/dinotxt/bin/python dinotxt_bridge.py annotate-axes >> "$L" 2>&1
say "frame-level rc=$?"
