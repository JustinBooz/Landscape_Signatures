#!/usr/bin/bash
# _b1_partners_queue.sh — geodesic distortion + δ-hyperbolicity (B1) on the two
# partner backbones, strictly sequential, RAM-gated. Runs on the 4090 (CUDA 1
# under PCI_BUS_ID — headless, watchdog-immune). Instrument already certified
# (GEODESIC_BATTERY_CERTIFIED.marker, 26/26); `all` runs the verdict chain.
# ~11 h per backbone measured on 7B. Never edit this file while it runs.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/b1_partners.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-40}

say() { echo "[b1p $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

gate() {
  while :; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    [ "$a" -ge "$MIN_FREE_GB" ] && return 0
    say "waiting: avail=${a}G (need ${MIN_FREE_GB}G)"
    sleep 300
  done
}

run() { local name="$1"; shift; gate; say "START $name"; "$@" >> "$LOG" 2>&1; say "END $name rc=$?"; }

say "=== B1 partner queue starting ==="

run b1_aim env LANDSCAPE_VARIANT=aim_v2 REDUCTION_TAG=native4096 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s07n_geodesics.py" all --k 50

run b1_vjepa2 env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s07n_geodesics.py" all --k 50

say "=== B1 partner queue done ==="
