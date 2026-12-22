#!/usr/bin/env bash
# Start/reopen the local review tool. No model fits or cloud processes are started.
set -euo pipefail
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
REVIEW_CACHE="${HOME}/.cache/landscape-signatures/national-review-v1"
REVIEW_UNIT=national-review-workbench-20261013.service
if systemctl --user is-active --quiet "$REVIEW_UNIT"; then
  echo 'National review workbench is running: http://127.0.0.1:8766/'
  exit 0
fi
mkdir -p "$REVIEW_CACHE"
systemctl --user reset-failed "$REVIEW_UNIT" 2>/dev/null || true
systemd-run --user --unit="$REVIEW_UNIT" \
  --description='National photographic review workbench (local CPU)' \
  --property=MemoryHigh=8G --property=MemoryMax=12G --property=CPUQuota=400% \
  --property=Restart=on-failure --property=RestartSec=10 \
  --property="WorkingDirectory=$REPO_DIR" \
  --property="StandardOutput=append:$REVIEW_CACHE/service.log" \
  --property="StandardError=append:$REVIEW_CACHE/service.log" \
  --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=4 \
  --setenv=MKL_NUM_THREADS=4 --setenv=SETTLE_S=5 \
  /bin/bash scripts/one_off/_gated_run.sh 4 national-review-workbench \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u \
  scripts/one_off/national_review_workbench.py --threads 4
echo 'Starting through the RAM gate (normally about 90 seconds): http://127.0.0.1:8766/'
echo "Log: $REVIEW_CACHE/service.log"
