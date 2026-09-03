#!/usr/bin/env bash
# _resource_watch.sh — report IDLE capacity so no resource sits unused.
#
# The recurring failure this exists to stop: the campaign's guards prevent COLLISIONS (per-device
# flocks, unit guards) but nothing notices when a device or the CPU pool goes IDLE. The user
# caught an idle 5090 three times on 2026-08-04 alone; each catch was hours of lost throughput.
#
# It only REPORTS — it never launches work. Launching is a judgement call (what is eligible
# depends on the phase, disk, and what other sessions are doing), and a runner that guesses wrong
# is worse than one that stays quiet. A line on stdout is an event the operator/agent acts on.
#
# Launch: systemd-run --user --unit=v2-reswatch -p ManagedOOMPreference=avoid \
#           /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_resource_watch.sh
set -u
CORES=$(nproc)
IDLE_CPU_CORES=${IDLE_CPU_CORES:-8}      # report when this many cores are free
POLL=${RESWATCH_POLL:-300}
STATE=""

while :; do
  msg=""
  # --- GPUs: a device with no compute process is idle capacity ---
  for line in $(nvidia-smi --query-gpu=index,name --format=csv,noheader | tr ' ' '_'); do
    idx=${line%%,*}
    name=$(echo "$line" | cut -d, -f2 | tr '_' ' ' | sed 's/^ //')
    uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
    n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -c "$uuid")
    [ "$n" -eq 0 ] && msg="${msg}IDLE GPU: $name (index $idx) — no compute process. "
  done
  # --- CPU: load average vs core count ---
  load=$(awk '{print int($1)}' /proc/loadavg)
  free_cores=$(( CORES - load ))
  [ "$free_cores" -ge "$IDLE_CPU_CORES" ] && \
    msg="${msg}IDLE CPU: ~${free_cores}/${CORES} cores free (load ${load}). "
  # --- report only on CHANGE, so a persistently idle box does not spam ---
  if [ -n "$msg" ] && [ "$msg" != "$STATE" ]; then
    echo "[$(date -Is)] $msg| units: $(systemctl --user list-units 'v2*' --state=active --no-legend | wc -l) active"
    STATE="$msg"
  fi
  [ -z "$msg" ] && STATE=""
  sleep "$POLL"
done
