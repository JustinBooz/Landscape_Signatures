#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd "$R"
while :; do
  state=$(systemctl --user show f3-landscape-consumers-recovery-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show f3-landscape-consumers-recovery-20260924.service -p Result --value)" = success
while :; do
  state=$(systemctl --user show f3-landscape-corpus-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show f3-landscape-corpus-20260924.service -p Result --value)" = success
while :; do
  state=$(systemctl --user show f3-landscape-post-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show f3-landscape-post-20260924.service -p Result --value)" = success
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=10
exec "$R/scripts/one_off/_gated_run.sh" 8 f3-landscape-external-caption "$PY" scripts/one_off/f3_landscape_external_caption_check.py
