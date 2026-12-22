#!/usr/bin/bash
# Channel B (ViT-L region × term evidence per axis pole; s38b) for the environment-axes frames.
# Waits for the patch session's text-term matrix + fit8 gather, then runs F3; then waits for the
# FD frame's channel-A pole terms and runs FD. GPU 0, ~1 GB VRAM; through the gated queue (20 G).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$R/v2_data/logs/env_axes.log
TXT=$GP/outputs_v2_vitl/region_terms/text_patch_matrix.npy
FIT8=$GP/outputs_v2_vitl/region_axes/gather/fit8_aligned.npy
say() { echo "[channel-b-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
runb() { ( cd "$GP" && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${ENV_AXES_GPU:-0} OMP_NUM_THREADS=8 "$PY" s38b_channel_b.py "$@" >> "$L" 2>&1 ); }
say "=== armed: waiting for $TXT + $FIT8 ==="
while [ ! -s "$TXT" ] || [ ! -s "$FIT8" ]; do sleep 300; done
say "inputs present; channel B for F3 via the gated queue"
/usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 20 channel-b-F3 /usr/bin/bash -c "cd $GP && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${ENV_AXES_GPU:-0} OMP_NUM_THREADS=8 $PY s38b_channel_b.py battery >> $L 2>&1 && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${ENV_AXES_GPU:-0} OMP_NUM_THREADS=8 $PY s38b_channel_b.py run --frame F3 >> $L 2>&1"
say "channel B F3 rc=$?"
say "waiting for the FD frame's channel-A pole terms"
while [ ! -s "$GP/outputs_v2_7b/env_axes/FD/pole_terms.json" ]; do sleep 300; done
/usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 20 channel-b-FD /usr/bin/bash -c "cd $GP && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${ENV_AXES_GPU:-0} OMP_NUM_THREADS=8 $PY s38b_channel_b.py run --frame FD >> $L 2>&1"
say "channel B FD rc=$?"
