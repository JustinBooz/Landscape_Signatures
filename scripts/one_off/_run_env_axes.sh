#!/usr/bin/bash
# Environment-axes lane (prereg v2/environment_axes_prereg.md, s38). Stages, in the order
# given on the command line:  f3-provisional (bootstrap the 30 registered axes → attribute ·
# extent · names · report, ~1 h)  |  f3-extend (s32 UNCHANGED, max_k 128, identity gate on
# axes 1–30, DAYS; then attribute · extent · names · report again)  |  fd (ViT-L CLS gather →
# derive FD → family tags → attribute · extent · names · report). Lint + battery run first
# every time (marker sha-pinned). CPU-only; the extension needs ~85 G RAM (3 views × 1M rows).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PYFLAKES=/home/jubooz/anaconda3/envs/dinotxt/bin/pyflakes
L=$R/v2_data/logs/env_axes.log
say() { echo "[env-axes $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
run() { ( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} "$PY" s38_environment_axes.py "$@" >> "$L" 2>&1 ); }
# GPU stages (Amendment 1): battery arm 7 + derive's deflated null on GPU ${ENV_AXES_GPU:-0}
rung() { ( cd "$GP" && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${ENV_AXES_GPU:-0} S32_DEVICE=cuda OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} "$PY" s38_environment_axes.py "$@" >> "$L" 2>&1 ); }
say "=== start: stages $* ==="
"$PYFLAKES" "$GP/s38_environment_axes.py" >> "$L" 2>&1 && "$PY" -m py_compile "$GP/s38_environment_axes.py" >> "$L" 2>&1
[ $? -ne 0 ] && { say "LINT FAILED"; exit 2; }
rung battery || { say "BATTERY FAILED"; exit 3; }
say "battery PASS"
for stage in "$@"; do
  case "$stage" in
    f3-provisional)
      run bootstrap-f3 || { say "bootstrap FAILED"; exit 4; }
      for c in attribute extent names report; do run "$c" --frame F3 || { say "F3 provisional $c FAILED"; exit 4; }; done
      say "F3 PROVISIONAL DONE (30 registered axes) — $GP/outputs_v2_7b/env_axes/F3/env_axes_report.md" ;;
    f3-extend)
      rung derive --frame F3 --max-k 128; rc=$?
      [ $rc -ne 0 ] && { say "F3 derive rc=$rc (5 = identity gate FAIL, frame voided)"; exit 5; }
      for c in attribute extent names report; do run "$c" --frame F3 || { say "F3 $c FAILED"; exit 6; }; done
      say "F3 EXTENDED DONE — $GP/outputs_v2_7b/env_axes/F3/env_axes_report.md" ;;
    f3-post)   # attribution · extent · names · report over ALL axes to the floor bar (K@0.5)
      for c in attribute extent names report; do run "$c" --frame F3 || { say "F3 post $c FAILED"; exit 6; }; done
      say "F3 POST DONE (all axes to the floor) — $GP/outputs_v2_7b/env_axes/F3/env_axes_report.md" ;;
    fd)
      run gather-vitl || { say "ViT-L gather FAILED (key mismatch)"; exit 7; }
      rung derive --frame FD --max-k 128; rc=$?
      [ $rc -ne 0 ] && { say "FD derive rc=$rc"; exit 8; }
      for c in attribute extent names report; do run "$c" --frame FD || { say "FD $c FAILED"; exit 9; }; done
      say "FD DONE — $GP/outputs_v2_7b/env_axes/FD/env_axes_report.md"
      # DINO local axes (Amendment 2): s34 on the FD residuals inside the 7B zones
      ( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} "$PY" s34_local_axes.py battery >> "$L" 2>&1 ) || { say "s34 battery FAILED"; exit 10; }
      ( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} "$PY" s34_local_axes.py derive --frame FD --rungs A B C --progress >> "$L" 2>&1 ) || { say "s34 FD derive FAILED"; exit 11; }
      say "DINO LOCAL AXES DONE — $GP/outputs_v2_7b/local_axes_FD/local_axes_report.md" ;;
    *) say "unknown stage $stage"; exit 1 ;;
  esac
done
say "ALL STAGES DONE ($*)"
exit 0
