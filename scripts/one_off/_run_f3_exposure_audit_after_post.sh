#!/usr/bin/env bash
# Wait for a fixed F3 post-fit photo package, then audit held-out response bands.
set -euo pipefail
R=/home/jubooz/landscape_signatures
BASE=${1:?base path}
UNIT=${2:?post-fit service name}
export F3_LANDSCAPE_BASE=$BASE OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=5
cd "$R"
while :; do
  state=$(systemctl --user show "$UNIT" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show "$UNIT" -p Result --value)" = success
test -s "$BASE/iso/common_panel/photographs/complete.json"
bash scripts/one_off/_gated_run.sh 4 f3-exposure-audit \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/audit_f3_content_exposure.py
