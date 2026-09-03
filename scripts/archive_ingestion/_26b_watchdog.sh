#!/usr/bin/bash
# Keep-alive watchdog for the 26B headline caption lane (user-directed
# 2026-08-15: "make sure the current captioning stays alive").
#
# The lane driver already self-heals INSIDE a run (client circuit breaker +
# 30 server attempts with backoff). This watchdog covers the layer above:
# the unit itself dying — attempts exhausted, driver crash, oomd kill, or a
# stopped unit — by restarting it whenever it is not active and the lane is
# not DONE. Exits cleanly once the DONE marker exists.
set -u
R=/home/jubooz/landscape_signatures
C=$R/v2_data/caption_campaign/captions
UNIT=camp-serve-gemma4-26b
DONE=$C/arm-empty_gemma4_26b.DONE.json
LOG=$R/v2_data/logs/26b_watchdog.log
say() { echo "[26b-wd $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "armed (unit=$UNIT)"
restarts=0
while :; do
  if [ -f "$DONE" ]; then
    say "lane DONE — watchdog exiting after $restarts restart(s)"
    exit 0
  fi
  state=$(systemctl --user is-active "$UNIT" 2>/dev/null || true)
  if [ "$state" != "active" ] && [ "$state" != "activating" ]; then
    n=$(/usr/bin/grep -c '"type": "caption"' "$C/arm-empty_gemma4_26b.jsonl" 2>/dev/null | head -1)
    say "unit state=$state and no DONE (captions=${n:-0}) — restarting"
    systemctl --user reset-failed "$UNIT" 2>/dev/null || true
    systemd-run --user --unit="$UNIT" -p ManagedOOMPreference=avoid \
      bash $R/scripts/archive_ingestion/_26b_bootstrap.sh >> "$LOG" 2>&1
    restarts=$((restarts + 1))
    sleep 300
  fi
  sleep 120
done
