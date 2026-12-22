#!/usr/bin/env bash
# s42 DINO.txt atom pass on the CONVERGED scene dictionary, through the runtime wrapper that repoints the module's
# hardcoded codes path and refuses on a vocabulary-mismatched pass_stats cache (both found 2026-09-20 12:10).
# The stale cache was moved aside, so the battery rebuilds the corpus reference on the live 13,460-term vocabulary.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/conv_fixups.log
say(){ echo "[s42-conv $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
say "=== battery (rebuilds pass_stats on the live vocabulary) ==="
gate 40 s42-battery-conv env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 \
  $PY scripts/one_off/s42_conv_run.py battery >>"$LOG" 2>&1 && say "battery rc=0" || { say "WARNING: battery rc!=0 — pass NOT run"; exit 1; }
say "=== atom pass ==="
gate 40 s42-run-conv env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 \
  $PY scripts/one_off/s42_conv_run.py run >>"$LOG" 2>&1 && say "atom pass rc=0" || say "WARNING: atom pass rc!=0"
say "=== S42 DONE ==="
