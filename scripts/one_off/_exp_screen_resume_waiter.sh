#!/usr/bin/bash
# Resume the corpus-wide expansion screener (paused 2026-09-02 ~19:45 so the patch
# stream owns both GPUs) once the patch stream is inactive. Per-tar checkpoints
# make the screener resume exactly where it stopped. Gated on host RAM (7B load
# transient ~40 G + 24 G steady).
set -u
R=/home/jubooz/landscape_signatures
LOG=$R/v2_data/logs/exp_screen.log
say() { echo "[screen-resume-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for vitl-patch-stream inactive ==="
while systemctl --user is-active --quiet vitl-patch-stream; do sleep 300; done
say "patch stream inactive -> relaunching screener through the gate (need 65G)"
exec /usr/bin/bash $R/scripts/one_off/_gated_run.sh 65 exp-screen /usr/bin/bash -c \
  "env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 SCREEN_ORDER=forward /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python $R/scripts/one_off/screen_expansion_corpuswide.py >> $LOG 2>&1"
