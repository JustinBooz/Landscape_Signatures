#!/bin/bash
# Waits until W4 pass 0 has ended (unit inactive) and the 5090 has room (< 20 GB used — the pipeline session's
# dictionary fits share the card since the 16:20 ruling), then queues the seven-site lever re-test through the memory
# gate. Never blocks on the unit's END line: the unit state + the card itself are the signal.
LOG=/home/jubooz/landscape_signatures/v2_data/logs/spatial_lever_test.log
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)
  if ! systemctl --user is-active --quiet spatial-record-w4 && [ "${used:-99999}" -lt 20000 ]; then break; fi
  sleep 120
done
echo "=== $(date '+%F %T') lever waiter: pass 0 ended, GPU 0 at ${used} MiB — launching" >> "$LOG"
cd /home/jubooz/landscape_signatures && exec /usr/bin/bash scripts/one_off/_gated_run.sh 20 spatial-lever-w1 /usr/bin/bash v2/spatial/_run_lever_test_w1.sh
