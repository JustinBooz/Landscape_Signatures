#!/usr/bin/bash
# _serial_queue.sh — ONE job at a time, memory-gated. Written 2026-08-10 after a
# coordinator oversubscription cascade (k=100 H0 and the ablation scorer both
# OOM-killed within minutes of each other). Standing rule for this machine:
# heavy jobs are QUEUED here, never launched ad hoc alongside each other.
#
# Contract:
#   * strictly sequential — the next job starts only when the previous exits
#   * each job waits for MIN_FREE_GB of AVAILABLE ram before it starts
#   * never starts while another heavy v2 unit is active (belt and braces)
#   * every job's rc is logged; a failure does NOT stop the queue (next job runs)
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/serial_queue.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-55}

say() { echo "[queue $(date +%H:%M:%S)] $*" >> "$LOG"; }

wait_quiet() {
  while :; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    # Block only on RAM-heavy lanes. GPU caption lanes (abl-lane-*, abl-ground,
    # the campaign) hold their model in VRAM and are modest on system RAM, so a
    # CPU queue job may run beside them — otherwise this queue would idle the CPU
    # for the whole multi-day campaign, which is the failure mode it exists to avoid.
    busy=$(systemctl --user list-units 'v2-*' 'abl-*' --state=active --no-legend 2>/dev/null \
           | /usr/bin/grep -cE 'serial-finish|scene-primary|geom-|abl-score|kprofile|density' || true)
    if [ "$a" -ge "$MIN_FREE_GB" ] && [ "${busy:-0}" -eq 0 ]; then return 0; fi
    say "waiting: avail=${a}G (need ${MIN_FREE_GB}G), other-heavy=${busy:-0}"
    sleep 300
  done
}

run() {  # run <name> <command...>
  local name="$1"; shift
  wait_quiet
  say "START $name"
  "$@" >> "$LOG" 2>&1
  say "END   $name rc=$?"
}

say "queue starting"

# 1. Scene-set density half — completes the M4 PRIMARY estimand on BOTH certified
#    signals (H0 already measured: 1 component / 100% / gap 0.0121).
run scene_density env LANDSCAPE_VARIANT=synthetic \
  SYNTH_OUT=$GP/outputs_synthetic/scene_collapsed_7b SYNTH_DIM=4096 \
  REDUCTION_TAG=native4096 HDBSCAN_KNN_K=50 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  $PY $GP/s09_hdbscan_aux.py

# 2. Re-read scene clusterability now that the density signal exists (2-signal verdict).
run scene_clusterability env LANDSCAPE_VARIANT=synthetic \
  SYNTH_OUT=$GP/outputs_synthetic/scene_collapsed_7b SYNTH_DIM=4096 \
  REDUCTION_TAG=native4096 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  $PY $GP/s07g_clusterability.py

# 3. k=100 CPU H0 confirmation — DROPPED from the queue (user, 2026-08-10: "skip k=100,
#    we'll do it later just for completeness sake. but we need to move on"). It is
#    belt-and-braces only: the k-PROFILE (k in {5,10,25,50}, all three backbones) already
#    contextualises the operating point, and k=100's headline reading is already in hand
#    (1 raw connected component). s07i now CACHES the CPU MST (fixed 2026-08-10), so a
#    later run is computed once and never repeated. To re-enable, uncomment:
# run h0_k100 env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 S07I_CPU=1 \
#   PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
#   $PY $GP/s07i_persistent_homology.py --k 100 --out-suffix _k100cpu

say "queue drained"
