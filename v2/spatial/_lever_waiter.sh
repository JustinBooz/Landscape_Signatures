#!/bin/bash
# Resume the seven-site lever re-test remainder (user 2026-09-16 17:25 "pause spatial and proceed on gpu1"): only when
# no dictionary-fit unit runs, no vLLM server is up, and GPU 1 (4090) is below 2 GB used. Then the driver resumes per
# arm file (existing arms skip) on GPU 1 in env spatial3d_cu128 through the memory gate.
LOG=/home/jubooz/landscape_signatures/v2_data/logs/spatial_lever_test.log
fits_running() { systemctl --user list-units --type=service --state=running,activating --no-legend | /usr/bin/grep -qE "sae-scene-conv|s36-refit-conv|s36-|s37"; }
vllm_running() { pgrep -f "vllm.entrypoints|_serve_vllm" >/dev/null; }
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | head -1)
  if ! fits_running && ! vllm_running && [ "${used:-99999}" -lt 2000 ]; then break; fi
  sleep 300
done
echo "=== $(date '+%F %T') lever waiter: fits done, GPU 1 at ${used} MiB — resuming the lever re-test remainder" >> "$LOG"
cd /home/jubooz/landscape_signatures && exec env GPU=1 ENV=spatial3d_cu128 /usr/bin/bash scripts/one_off/_gated_run.sh 20 spatial-lever-w1 /usr/bin/bash v2/spatial/_run_lever_test_w1.sh
