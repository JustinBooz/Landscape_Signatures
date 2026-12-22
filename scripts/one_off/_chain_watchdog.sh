#!/usr/bin/bash
# Stall watchdog (2026-09-05 20:40): oomd kills leave no log line; watchers on logs alone missed a 10 h stall.
# Every 10 min: if a stage unit expected to be running is not active and has no END line, log a STALL line.
cd /home/jubooz/landscape_signatures; L=v2_data/logs/post_sweep.log; Q=v2_data/logs/gated_queue.log
while :; do
  for u in s36-region-sae s37-region-terms post-score s35-crosscheck; do
    if ! systemctl --user -q is-active $u 2>/dev/null; then
      st=$(systemctl --user show -p Result --value $u 2>/dev/null)
      if [ -n "$st" ] && [ "$st" != "success" ] && ! /usr/bin/grep -q "^\[$u .*\] END rc=" "$Q"; then
        echo "[watchdog $(date '+%m-%d %H:%M:%S')] STALL: unit $u is not active (Result=$st) and never logged END — needs a relaunch" >> "$L"
      fi
    fi
  done
  /usr/bin/grep -q "POST-SCORE TAIL DONE" "$L" && exit 0
  sleep 600
done
