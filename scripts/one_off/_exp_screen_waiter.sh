#!/usr/bin/bash
# RAM-gated launcher for the corpus-wide expansion screen. The 7B checkpoint
# load transiently needs ~40G host RAM (a 30G cap OOM-killed it 2026-08-26),
# and FINCH holds ~70G while it runs — so wait for real headroom first.
set -u
R=/home/jubooz/landscape_signatures
LOG=$R/v2_data/logs/exp_screen.log
say() { echo "[screen-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for 3x consecutive avail>=70G (FINCH holds ~70G) ==="
ok=0
while [ $ok -lt 3 ]; do
  a=$(free -g | awk '/^Mem:/{print $7}')
  if [ "$a" -ge 70 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 180
done
say "RAM gate passed; starting screener (resumes from per-tar parts)"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  $R/scripts/one_off/screen_expansion_corpuswide.py >> "$LOG" 2>&1
say "screener rc=$?"
