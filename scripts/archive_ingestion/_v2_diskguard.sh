#!/bin/bash
# _v2_diskguard.sh — root-disk failsafe for the v2 campaign (2026-07-19).
# The expansion-first relief window is budgeted to bottom out around ~70GB free; this guard only
# acts if the budget is WRONG: below 35GB it stops every writer (extraction + downloads) and drops
# an ALARM marker, preventing mid-write ENOSPC corruption. It never restarts anything itself.
# Launch:
#   systemd-run --user --unit=v2-diskguard -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_v2_diskguard.sh
set -u
REPO=/home/jubooz/landscape_signatures
LOG=$REPO/v2_data/logs/diskguard.log
ALARM=$REPO/v2_data/DISK_ALARM.marker
warned=0
while :; do
  avail=$(df --output=avail -B1G / | tail -1 | tr -d ' ')
  if [ "$avail" -lt 35 ]; then
    echo "[$(date -Is)] ALARM: ${avail}GB free < 35GB — stopping all v2 writers" | tee -a "$LOG"
    date -Is > "$ALARM"
    # re-sweep while the alarm stands: v2fin-waiter can LAUNCH v2-finalize mid-alarm (review #10)
    while [ -f "$ALARM" ]; do
      for u in v2-expfirst v2stream-7b v2run-panoch v2-finalize v2part-aim v2part-vjepa2 \
               v2run-flickr v2run-commons; do
        systemctl --user is-active --quiet "$u" && systemctl --user stop "$u" \
          && echo "[$(date -Is)]   stopped $u" | tee -a "$LOG"
      done
      echo "[$(date -Is)] writers stopped; guard re-sweeps every 10 min. Free space, remove $ALARM, re-systemd-run the units." | tee -a "$LOG"
      sleep 600
    done
  elif [ "$avail" -lt 60 ] && [ "$warned" -eq 0 ]; then
    echo "[$(date -Is)] WARN: ${avail}GB free < 60GB (budgeted floor ~70GB — watch this)" | tee -a "$LOG"
    warned=1
  elif [ "$avail" -ge 80 ]; then
    warned=0
  fi
  sleep 300
done
