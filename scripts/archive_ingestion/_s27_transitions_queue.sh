#!/usr/bin/bash
# _s27_transitions_queue.sh — oriented half-disc transition scan on all three
# backbones (registered: config/s27_region_discovery_preregistration.yaml;
# instrument certified via DIMREGION_TRANSITIONS_CERTIFIED.marker — the stage
# refuses to run if the marker is absent or the code sha1 changed).
# 5090 (CUDA 0), sequential, RAM-gated. Never edit while running.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/s27_transitions.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-40}

say() { echo "[s27t $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
gate() {
  while :; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    [ "$a" -ge "$MIN_FREE_GB" ] && return 0
    say "waiting: avail=${a}G (need ${MIN_FREE_GB}G)"; sleep 300
  done
}
run() { local name="$1"; shift; gate; say "START $name"; "$@" >> "$LOG" 2>&1; say "END $name rc=$?"; }

say "=== s27 transitions queue starting ==="

run trans_7b env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s27_dimension_regions.py" --stage transitions

run trans_aim env LANDSCAPE_VARIANT=aim_v2 REDUCTION_TAG=native4096 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s27_dimension_regions.py" --stage transitions

run trans_vjepa2 env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s27_dimension_regions.py" --stage transitions

say "=== s27 transitions queue done ==="
