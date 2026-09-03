#!/bin/bash
# _v2_finalize_waiter.sh — polls the four download-lane completion signals and
# launches the finalization driver exactly once. Rebuilt 2026-07-17 on takeover
# (the original auto-trigger lived in the disconnected operator's session).
# Launch: systemd-run --user --unit=v2fin-waiter -p ManagedOOMPreference=avoid \
#           /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_v2_finalize_waiter.sh
set -u
GREP=/usr/bin/grep
L=/home/jubooz/landscape_signatures/v2_data/logs
say(){ echo "[$(date +%F' '%T)] [fin-waiter] $*"; }
say "armed — waiting for google+apple+pano_ch CAMPAIGN_COMPLETE + exp-finish DONE"
while :; do
  ok=1
  $GREP -q "CAMPAIGN_COMPLETE" "$L/run_google.log" 2>/dev/null || ok=0
  $GREP -q "CAMPAIGN_COMPLETE" "$L/run_apple.log" 2>/dev/null || ok=0
  $GREP -q "CAMPAIGN_COMPLETE" "$L/run_panoch.log" 2>/dev/null || ok=0
  $GREP -q "\[exp-finish\] DONE" "$L/exp_finish.log" 2>/dev/null || ok=0
  [ "$ok" = 1 ] && break
  sleep 300
done
say "all four lanes complete — launching v2-finalize"
systemd-run --user --unit=v2-finalize -p ManagedOOMPreference=avoid \
  /usr/bin/bash -c "bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_run_v2_finalize.sh >> $L/finalize.log 2>&1"
say "v2-finalize launched; waiter exiting."
