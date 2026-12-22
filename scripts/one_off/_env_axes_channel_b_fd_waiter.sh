#!/usr/bin/bash
# Channel B for the FD frame only (s38b): waits for FD's channel-A pole terms, then runs through
# the gated queue at the MEASURED peak of the F3 run (31 GB RSS: 26 GB file-backed fit8 memmap +
# 4.6 GB profile cache) — gate 35 G. Replaces the FD half of _env_axes_channel_b_waiter.sh.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$R/v2_data/logs/env_axes.log
say() { echo "[channel-b-fd-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "=== armed: waiting for FD/pole_terms.json (gate 35 G) ==="
while [ ! -s "$GP/outputs_v2_7b/env_axes/FD/pole_terms.json" ]; do sleep 300; done
/usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 35 channel-b-FD /usr/bin/bash -c "cd $GP && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${ENV_AXES_GPU:-0} OMP_NUM_THREADS=8 $PY s38b_channel_b.py run --frame FD >> $L 2>&1"
say "channel B FD rc=$?"
