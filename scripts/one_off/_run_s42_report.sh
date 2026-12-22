#!/usr/bin/env bash
# Re-run the DINO.txt atom pass once its consumers have finished reading the current outputs, so that `report.md`
# is finally written. The pass itself SUCCEEDED at 2026-09-20 12:27 and its data outputs are on disk; it raised
# KeyError('n_named') at its very last statement because a field had been renamed to `n_named_z3_vacuous_at_N1000`
# and the report string was never updated, which is why report.md still dated 2026-09-07. The string is fixed;
# this re-run costs about six minutes and rewrites the same numbers plus the report.
# Waits for `post-s42` so the two do not race on atom_summary.parquet.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/conv_fixups.log
say(){ echo "[s42-report $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
w=0
while systemctl --user is-active --quiet post-s42; do
  [ $((w % 1800)) -eq 0 ] && echo "[s42-report $(date '+%m-%d %H:%M:%S')]   waiting for post-s42 to stop reading the outputs (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
say "=== re-running the atom pass so report.md is written ==="
/usr/bin/bash scripts/one_off/_gated_run.sh 40 s42-report env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 \
  $PY scripts/one_off/s42_conv_run.py run >>"$LOG" 2>&1 && say "rc=0; report $(date -r graph_pipeline/outputs_v2_7b/interrogation/dinotxt_atom_pass/report.md '+%m-%d %H:%M' 2>/dev/null)" \
  || say "WARNING: rc!=0"
say "=== S42 REPORT DONE ==="
