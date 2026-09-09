#!/usr/bin/bash
# Stall watchdog (2026-09-05 20:40): oomd kills leave no log line; watchers on logs alone missed a 10 h stall.
# Every 10 min: if a stage unit expected to be running is not active and has no END line, log a STALL line.
cd /home/jubooz/landscape_signatures; L=v2_data/logs/post_sweep.log; Q=v2_data/logs/gated_queue.log
while :; do
  for u in s36-refit-e20 s37-region-terms s35-crosscheck; do
    if ! systemctl --user -q is-active $u 2>/dev/null; then
      st=$(systemctl --user show -p Result --value $u 2>/dev/null)
      if [ -n "$st" ] && [ "$st" != "success" ] && ! /usr/bin/grep -q "^\[$u .*\] END rc=" "$Q"; then
        echo "[watchdog $(date '+%m-%d %H:%M:%S')] STALL: unit $u is not active (Result=$st) and never logged END — needs a relaunch" >> "$L"
      fi
    fi
  done
  [ -f graph_pipeline/outputs_v2_vitl/region_terms/REGION_TERMS_DONE.marker ] && exit 0   # the amended reg.-3 run ends the e20 chain
  sleep 600
done
