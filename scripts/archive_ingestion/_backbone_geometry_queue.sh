#!/usr/bin/bash
# _backbone_geometry_queue.sh — bring AIM and V-JEPA2 up to 7B's geometry coverage.
# Written 2026-08-10 (user: "geometries need to be done on all backbones"). The v2
# local-dimension REGION field exists for 7b_v2 only; the partners have no
# ws1_units / ws1_global_frame / ws1_unit_geometry at all, so every regional and
# local-dimension statement currently rests on one representation.
#
# Chain per backbone (same order 7B used on 2026-08-09): s17 admin units ->
# s18 global frame -> s19 per-unit geometry + nesting. s19 is GPU-ONLY by standing
# project rule; s17/s18 are CPU. Strictly sequential, RAM-gated, one backbone at a
# time — the queue discipline from _serial_queue.sh applies here too.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/backbone_geometry.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-50}

say() { echo "[bbgeo $(date +%H:%M:%S)] $*" >> "$LOG"; }
gate() {
  while :; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    [ "$a" -ge "$MIN_FREE_GB" ] && return 0
    say "waiting: avail=${a}G (need ${MIN_FREE_GB}G)"; sleep 180
  done
}
run() { local n="$1"; shift; gate; say "START $n"; "$@" >> "$LOG" 2>&1; say "END   $n rc=$?"; }

say "backbone geometry queue starting"
for V in aim_v2 vjepa2_v2; do
  case $V in vjepa2_v2) T=native1664;; *) T=native4096;; esac
  run "s17_$V" env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $PY $GP/s17_admin_units.py
  run "s18_$V" env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $PY $GP/s18_global_frame.py
  run "s19_$V" env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T S19_DEVICE=cuda \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $PY $GP/s19_unit_geometry.py
done
say "backbone geometry queue drained"
