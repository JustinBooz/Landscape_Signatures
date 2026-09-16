#!/bin/bash
# Seven-site lever re-test waiter (queue owner, 2026-09-16 06:50): starts only when pass 0 has ended (no
# spatial-record-w4* unit), no dictionary-fit unit runs, no vLLM server is up and GPU 0 is below 8 GB — i.e. the
# user's sequencing (fits first) is respected and the 5090 is actually free. Runs on GPU 0 through the memory gate.
LOG=/home/jubooz/landscape_signatures/v2_data/logs/spatial_lever_test.log
fits_running() { systemctl --user list-units --type=service --state=running,activating --no-legend | /usr/bin/grep -qE "sae-scene-conv|s36-refit-conv"; }
pass0_running() { systemctl --user list-units --type=service --state=running,activating --no-legend | /usr/bin/grep -qE "spatial-record-w4"; }
vllm_running() { pgrep -f "vllm.entrypoints|_serve_vllm" >/dev/null; }
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)
  if ! pass0_running && ! fits_running && ! vllm_running && [ "${used:-99999}" -lt 8000 ]; then break; fi
  sleep 180
done
echo "=== $(date '+%F %T') lever waiter: pass 0 ended, fits done, GPU 0 at ${used} MiB — launching" >> "$LOG"
cd /home/jubooz/landscape_signatures && exec /usr/bin/bash scripts/one_off/_gated_run.sh 20 spatial-lever-w1 /usr/bin/bash v2/spatial/_run_lever_test_w1.sh
