#!/usr/bin/env bash
# Battery-then-run for the two instruments that refused on 2026-09-20 because their battery markers were not current.
#   [1] s42 DINO.txt atom pass — its marker went stale the moment I fixed the KeyError in its report line, because
#       the marker pins the module sha. The pass itself already succeeded at 12:27 and its data outputs stand; this
#       re-run exists so `report.md` is finally written on the current code.
#   [2] s52 STL discovery — its marker was simply missing; I queued `run` without `battery`, the same omission that
#       made the atom pass refuse the first time. Both instruments certify before they are allowed to touch real data.
# Lesson recorded rather than repeated: every instrument here refuses without a CURRENT battery, and editing the
# module invalidates it. Queue `battery` before `run`, always.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/conv_fixups.log
say(){ echo "[battery-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
say "=== [1a] s42 battery (module sha changed when the report line was fixed) ==="
if gate 40 s42-battery-2 env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 \
     $PY scripts/one_off/s42_conv_run.py battery >>"$LOG" 2>&1; then
  say "s42 battery rc=0"
  say "=== [1b] s42 run (writes report.md) ==="
  gate 40 s42-run-2 env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 \
    $PY scripts/one_off/s42_conv_run.py run >>"$LOG" 2>&1 \
    && say "s42 run rc=0; report $(date -r graph_pipeline/outputs_v2_7b/interrogation/dinotxt_atom_pass/report.md '+%m-%d %H:%M' 2>/dev/null)" \
    || say "WARNING: s42 run rc!=0"
else
  say "WARNING: s42 battery rc!=0 — run skipped"
fi
say "=== [2a] s52 STL discovery battery ==="
if gate 40 s52-battery env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s52_stl_discovery.py battery >>"$LOG" 2>&1; then
  say "s52 battery rc=0"
  say "=== [2b] s52 STL discovery run ==="
  gate 40 s52-run-2 env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s52_stl_discovery.py run >>"$LOG" 2>&1 \
    && say "s52 run rc=0" || say "WARNING: s52 run rc!=0"
else
  say "WARNING: s52 battery rc!=0 — run skipped"
fi
say "=== BATTERY-THEN-RUN DONE ==="
