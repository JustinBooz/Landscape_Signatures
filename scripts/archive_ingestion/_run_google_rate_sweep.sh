#!/bin/bash
# _run_google_rate_sweep.sh — find the max sustainable google download rate (single IP,
# polite escalation; the circuit breaker + attempts ledger make each stage safe/resumable).
# Stages escalate (workers, tile-rps); a stage aborts the sweep on nonzero rc (breaker/429 storm).
set -uo pipefail
export PATH=/home/jubooz/anaconda3/condabin:/home/jubooz/anaconda3/bin:$PATH
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd /home/jubooz/landscape_signatures/scripts/archive_ingestion
for cfg in "12 64" "16 128" "24 256" "32 512"; do
  set -- $cfg; W=$1; T=$2
  echo "=== STAGE workers=$W tile-rps=$T max-rps=$W ==="
  "$PY" reproject_fix.py --source google --pilot 300 --pilot-seed 0 --workers "$W" --tile-rps "$T" --max-rps "$W"
  RC=$?
  echo "STAGE_RC=$RC workers=$W tile-rps=$T"
  if [ $RC -ne 0 ]; then echo "SWEEP_ABORT at workers=$W tile-rps=$T"; break; fi
done
echo SWEEP_DONE
