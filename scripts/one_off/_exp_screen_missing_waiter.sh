#!/usr/bin/bash
# Waits for the main corpus-wide screener to finish ("ALL TARS DONE" in its
# log and BOTH screener units — exp-screen + the reverse-order exp-screen-rev — inactive), then runs the member_missing second
# pass on the freed 5090 and writes the separated report. Audit 2026-09-02.
set -u
R=/home/jubooz/landscape_signatures
MAIN=$R/v2_data/logs/exp_screen.log
LOG=$R/v2_data/logs/exp_screen_missing.log
say() { echo "[screen-miss-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for main screener (ALL TARS DONE + unit inactive) ==="
while :; do
  if /usr/bin/grep -q "ALL TARS DONE" "$MAIN" && ! systemctl --user is-active --quiet exp-screen && ! systemctl --user is-active --quiet exp-screen-rev; then break; fi
  sleep 300
done
a=$(free -g | awk '/^Mem:/{print $7}')
while [ "$a" -lt 45 ]; do say "RAM avail ${a}G < 45G, waiting"; sleep 180; a=$(free -g | awk '/^Mem:/{print $7}'); done
GPU=${SCREEN_GPU:-0}
say "main screener done; starting missing pass on CUDA_VISIBLE_DEVICES=$GPU"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=6 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  $R/scripts/one_off/screen_expansion_missing_pass.py >> "$LOG" 2>&1
say "missing pass rc=$?"
