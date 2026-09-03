#!/usr/bin/bash
# _gated_run.sh <need_gb> <name> <command...>
# Serialized START (one job enters at a time) WITHOUT head-of-line blocking:
# the RAM wait happens OUTSIDE the lock, so a job needing 62G can never block
# a job needing 30G that could run now (fixed 2026-08-28 after exactly that).
# Inside the lock we re-verify RAM, then start; the lock is released once the
# job is running, so the next feasible job can enter.
set -u
NEED=$1; NAME=$2; shift 2
LOG=/home/jubooz/landscape_signatures/v2_data/logs/gated_queue.log
LOCK=/home/jubooz/landscape_signatures/v2_data/.gated_queue.lock
say() { echo "[$NAME $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "queued (need ${NEED}G)"
while :; do
  ok=0
  while [ $ok -lt 2 ]; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    if [ "$a" -ge "$NEED" ]; then ok=$((ok+1)); else ok=0; fi
    sleep 45
  done
  # RAM looks available -> take the start lock briefly and re-verify
  exec 9>"$LOCK"
  if flock -w 300 9; then
    a=$(free -g | awk '/^Mem:/{print $7}')
    if [ "$a" -ge "$NEED" ]; then
      say "START (avail ${a}G)"
      # START THE JOB WHILE HOLDING THE LOCK, then settle, then release: the
      # next candidate must re-read "available" only after this job has grown
      # into its footprint. (Audit 2026-09-01: the earlier version slept and
      # released BEFORE launching, so the settle protected nothing — three
      # match pairs were admitted 5 min apart at 89G/88G/37G and OOM-killed.)
      "$@" &
      JOB=$!
      sleep "${SETTLE_S:-300}"
      flock -u 9
      wait "$JOB"
      rc=$?
      say "END rc=$rc"
      exit $rc
    fi
    flock -u 9
  fi
done
