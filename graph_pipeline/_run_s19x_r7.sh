#!/bin/bash
# Waits for the GPU to be free (user pipeline job), then runs the EXPLORATORY
# s19x h3-r7 local-dimension battery (GPU) and refreshes the webapp plates.
# Launch:  systemd-run --user --unit=s19x-r7 -p ManagedOOMPreference=avoid \
#            bash /home/jubooz/landscape_signatures/graph_pipeline/_run_s19x_r7.sh
# Logs:    graph_pipeline/s19x_r7.log
set -euo pipefail
LOG=/home/jubooz/landscape_signatures/graph_pipeline/s19x_r7.log
exec >"$LOG" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GREP=/usr/bin/grep   # interactive grep is ugrep — never rely on bare grep

echo "[waiter] started $(date) — waiting for a free GPU (two 120s checks < 2 GB used)"
ok=0
while [ "$ok" -lt 2 ]; do
  sleep 120
  used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
  [ -z "$used" ] && used=0
  if [ "$used" -lt 2000 ]; then ok=$((ok+1)); else ok=0; fi
  echo "[waiter] $(date +%H:%M) max-proc-mem=${used}MiB ok=${ok}"
done

echo "[s19x] GPU free — launching $(date)"
cd /home/jubooz/landscape_signatures/graph_pipeline
REDUCTION_TAG=native4096 S19_DEVICE=cuda OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
  $PY s19x_h3r7.py --floor 1000
echo "[s19x] done rc=$?"

echo "[webapp] refreshing plates (localid now r7-supported) $(date)"
cd /home/jubooz/landscape_signatures/webapp
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 $PY - <<'EOF'
import prepare_data as P
P.export_hr_fields()
EOF
$PY - <<'EOF'
import prepare_extras as X
X.export_heroes()
EOF
echo "S19X_R7_CHAIN_DONE rc=0 $(date)"
