#!/bin/bash
# Spatial lane resume (queue owner, 2026-09-15 20:45). The user's sequencing rulings (16:20, 16:27, 20:32) put the
# dictionary fits first and stopped W4 pass 0 (resumable per cell) to free the 5090. This waiter resumes the lane only
# when the fits are done and the card is actually free: no sae-scene-conv-7b-* / s36-refit-conv units, no vLLM server,
# GPU 0 below 8 GB used, spatial-record-w4 inactive. Then: pass 0 (remaining ~17,700 cells, ~3.5 h) → lever re-test.
LOG=/home/jubooz/landscape_signatures/v2_data/logs/spatial_record_build.log
fits_running() { systemctl --user list-units --type=service --state=running,activating --no-legend | /usr/bin/grep -qE "sae-scene-conv|s36-refit-conv"; }
vllm_running() { pgrep -f "vllm.entrypoints|_serve_vllm" >/dev/null; }
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)
  if ! fits_running && ! vllm_running && [ "${used:-99999}" -lt 8000 ] && ! systemctl --user is-active --quiet spatial-record-w4; then break; fi
  sleep 180
done
echo "=== $(date '+%F %T') resume waiter: fits done, no vLLM, GPU 0 at ${used} MiB — resuming pass 0" >> "$LOG"
cd /home/jubooz/landscape_signatures || exit 1
/usr/bin/bash scripts/one_off/_gated_run.sh 20 spatial-record-w4-r2 /usr/bin/bash v2/spatial/_run_record_stream_w4.sh; rc=$?
echo "=== $(date '+%F %T') resume waiter: pass 0 unit ended rc=$rc — queuing the lever re-test" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
exec /usr/bin/bash scripts/one_off/_gated_run.sh 20 spatial-lever-w1 /usr/bin/bash v2/spatial/_run_lever_test_w1.sh
