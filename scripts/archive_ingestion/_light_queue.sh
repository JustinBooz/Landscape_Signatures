#!/usr/bin/bash
# _light_queue.sh — SECOND controlled lane, for jobs with a small RAM footprint.
# Companion to _serial_queue.sh (the heavy lane). Rationale (2026-08-10): after the
# scorer's dense-matrix bug was fixed, the heavy jobs dropped to 2-5 GB each and are
# single-threaded for long stretches — one strict queue then leaves ~21 cores and
# ~110 GB idle. Two RAM-gated lanes give at most two concurrent jobs, which is
# controlled concurrency, not the ad-hoc launching that caused the OOM cascade.
#
# Rule: only jobs whose measured peak is < LIGHT_MAX_GB belong here.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/light_queue.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MIN_FREE_GB=${MIN_FREE_GB:-60}

say() { echo "[light $(date +%H:%M:%S)] $*" >> "$LOG"; }

gate() {
  while :; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    [ "$a" -ge "$MIN_FREE_GB" ] && return 0
    say "waiting: avail=${a}G (need ${MIN_FREE_GB}G)"
    sleep 180
  done
}

run() { local name="$1"; shift; gate; say "START $name"; "$@" >> "$LOG" 2>&1; say "END   $name rc=$?"; }

say "light queue starting"

# Cross-backbone global intrinsic dimension — 7B already read ~22 (DANCo+PH-dim
# consensus, 2026-08-09). These give the partner numbers so the ID can be quoted as a
# cross-representation comparison rather than a single-backbone figure. CPU streaming
# over the existing kNN; measured peak on the 7B run was a few GB.
for V in aim_v2 vjepa2_v2; do
  case $V in vjepa2_v2) T=native1664;; *) T=native4096;; esac
  run "idcheck_$V" env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $PY $GP/s07j_id_crosscheck.py
  run "idextra_$V" env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $PY $GP/s07m_id_extra.py
done

say "light queue drained"
