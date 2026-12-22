#!/usr/bin/env bash
# The two derived readings the convergence pre-registration §3 also owes ("...and their capture badges"), which
# depend on the rebuilt atoms and on the DINO.txt pass, so they sit behind `conv-queue-cpu`:
#   [1] s40_fd_capture_check — the capture-sequence badge for the FD lineage-specific atoms (its current file is
#       dated 2026-09-06 and was computed on the 414-atom pre-convergence set; the converged set is far larger).
#   [2] s39e_regional_atom_annex — the per-(atom, zone) annex that joins the statistics, the capture badge, channel A
#       and the DINO.txt reading. Its current file is dated 2026-09-11 and needs the s42 re-run that conv-queue-cpu
#       performs, so it must run after that queue, not beside it.
# Both are CPU only and non-fatal: a failure is logged and the other still runs.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/conv_queue_tail.log
say(){ echo "[conv-tail $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
w=0
while systemctl --user is-active --quiet conv-queue-cpu; do
  [ $((w % 3600)) -eq 0 ] && echo "[conv-tail $(date '+%m-%d %H:%M:%S')]   waiting for conv-queue-cpu (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
say "=== [1] FD capture-sequence badges on the rebuilt lineage atoms ==="
/usr/bin/bash scripts/one_off/_gated_run.sh 30 s40-capture-check env CUDA_VISIBLE_DEVICES= nice -n 10 \
  $PY graph_pipeline/s40_fd_capture_check.py >>"$LOG" 2>&1 && say "capture check rc=0" || say "WARNING: capture check rc!=0"
say "=== [2] regional-atom annex (statistics + badge + channel A + DINO.txt reading) ==="
/usr/bin/bash scripts/one_off/_gated_run.sh 30 s39e-annex env CUDA_VISIBLE_DEVICES= nice -n 10 \
  $PY graph_pipeline/s39e_regional_atom_annex.py >>"$LOG" 2>&1 && say "annex rc=0" || say "WARNING: annex rc!=0"
say "=== CONV QUEUE TAIL DONE ==="
