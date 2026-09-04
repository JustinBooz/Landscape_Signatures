#!/usr/bin/bash
# Resume the corpus-wide expansion screener (paused 2026-09-02 19:45 so the patch
# stream owns both GPUs) once the patch stream has RUN and then gone inactive.
# Post-reboot 2026-09-03: the stream may be down at arm time, so first wait for it
# to come back (fallback: if it is not back within FALLBACK_MIN minutes, start the
# screener anyway — the patch session can ask for a pause). Per-tar checkpoints
# make the screener resume exactly where it stopped; gated on host RAM (7B load
# transient ~40 G + 24 G steady).
set -u
R=/home/jubooz/landscape_signatures
LOG=$R/v2_data/logs/exp_screen.log
say() { echo "[screen-resume-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
FALLBACK_MIN=${FALLBACK_MIN:-2}
say "=== armed: waiting for vitl-patch-stream to be active, then inactive (fallback ${FALLBACK_MIN} min) ==="
t=0
until systemctl --user is-active --quiet vitl-patch-stream; do
  sleep 60; t=$((t+1))
  if [ "$t" -ge "$FALLBACK_MIN" ]; then say "patch stream not back after ${FALLBACK_MIN} min -> starting screener (fallback)"; break; fi
done
# GPU-0 ordering agreed with the patch session (2026-09-04): the post-sweep chain
# (certification -> 7B fit-sample 8x8 pass on GPU 0, ~20 GB VRAM) goes BEFORE the
# screener (19 GB) — the two cannot share the 5090. Wait until no patch unit
# (vitl-patch*, certify-1, 7b-sample, certify-2 — the patch session's exact names) is active;
# its later stages (post-sweep s35-s37) share the cards and do not block the screener.
MARKER=$R/graph_pipeline/outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker   # written at the outputs root (19:54 2026-09-04), not under certification/
# Busy while the patch chain has not yet certified (marker absent AND its post-sweep
# driver is alive) or any of its GPU-0 units is active — closes the gap between the
# sweep ending and certify-1 being admitted (2026-09-04 14:25).
busy() { { [ ! -f "$MARKER" ] && systemctl --user is-active --quiet post-sweep; } || systemctl --user list-units --no-legend --state=active 'vitl-patch*' 'certify-1*' '7b-sample*' 'certify-2*' 2>/dev/null | /usr/bin/grep -q .; }
if busy; then
  say "patch chain active -> waiting for sweep + post-sweep (7B pass) to finish"
  while busy; do sleep 300; done
  say "patch chain inactive -> relaunching screener through the gate (need 65G)"
fi
# VRAM guard (2026-09-04 20:05): s35 region axes / env-axes-fd / the max-extent test now share the cards; the 7B screener
# needs ~20 GB on GPU 0 — wait until that much is free there (host-RAM gating alone cannot see it).
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)" -lt 11000 ]; do say "GPU 0 busy ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) MiB used) — waiting"; sleep 180; done
exec /usr/bin/bash $R/scripts/one_off/_gated_run.sh 65 exp-screen /usr/bin/bash -c \
  "env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 SCREEN_ORDER=forward /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python $R/scripts/one_off/screen_expansion_corpuswide.py >> $LOG 2>&1"
