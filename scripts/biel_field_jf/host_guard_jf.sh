#!/usr/bin/env bash
# Host-memory guard for opportunistic engineering (user ruling 2026-10-21 14:29): every 5 s read MemAvailable and the host memory PSI
# (full avg10); after 2 consecutive bad polls (MemAvailable < MIN_GB or PSI full avg10 >= PSI_MAX) stop ONE engineering unit, in the
# order of $UNITS (first listed = first stopped), then re-check. Only the listed biel-jf-* units are ever touched; the national launcher's
# own limits (24 GiB, PSI 10, three 10 s polls) are never reached first. Log: $LOG.
MIN_GB=${MIN_GB:-40}; PSI_MAX=${PSI_MAX:-3}; LOG=${LOG:-/home/jubooz/landscape_signatures/v2_data/biel_joint_field_engineering_20261021/host_guard.log}
UNITS=${UNITS:-"biel-jf-card-4090 biel-jf-card-5090 biel-jf-r2-staged-pretrain2 biel-jf-r2-cert biel-jf-r1-cert"}
bad=0; echo "$(date -Iseconds) guard start MIN_GB=$MIN_GB PSI_MAX=$PSI_MAX units: $UNITS" >> $LOG
while true; do
  av=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo); psi=$(awk '/^full/ {split($2,a,"="); print a[2]}' /proc/pressure/memory)
  if [ "$av" -lt "$MIN_GB" ] || awk -v p="$psi" -v m="$PSI_MAX" 'BEGIN {exit !(p >= m)}'; then bad=$((bad + 1)); else bad=0; fi
  if [ $bad -ge 2 ]; then
    for u in $UNITS; do
      if systemctl --user is-active --quiet "$u"; then echo "$(date -Iseconds) MemAvailable ${av} GiB psi_full_avg10 ${psi}: stopping $u" >> $LOG; systemctl --user stop "$u"; break; fi
    done; bad=0; sleep 20
  fi
  sleep 5
done
