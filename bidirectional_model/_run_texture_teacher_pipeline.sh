#!/bin/bash
# Strict-sequential driver for the L3 texture-appearance TEACHER (stages T2+T3).
# Gates on ARTIFACTS (not markers): waits for T1 download to finish, then for the GPU/
# historic-inference workflow to clear, then runs T2 (embed) -> T3 (prototypes), health-
# checking each output before proceeding. Stops cleanly if a health gate fails (no lying
# markers). T4 (texture channel) + T5 (heads+retrain) are built/added separately.
set -u
ROOT=/home/jubooz/landscape_signatures
TEA=$ROOT/graph_pipeline/outputs/flora/teacher
LOG=$TEA/pipeline.log
CONDA="/home/jubooz/anaconda3/condabin/conda run --no-capture-output -n baukultur_vpr"  # abs path: systemd --user env is minimal
mkdir -p "$TEA"
say(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "=== texture teacher driver start (T2+T3) ==="

PLAN_N=$($CONDA python -c "import pandas as pd;print(len(pd.read_parquet('$TEA/teacher_plan.parquet')))" 2>/dev/null)
PLAN_N=${PLAN_N:-71749}; THRESH=$(( PLAN_N * 9 / 10 ))
say "T1 gate: downloader done AND (manifest OR images>=$THRESH/$PLAN_N)"

# --- wait for T1 download ---
while true; do
  dl=0; pgrep -af "download_flora_teacher" | grep -qv pgrep && dl=1
  n=$(find "$TEA/images" -type f 2>/dev/null | wc -l)
  if [ "$dl" -eq 0 ] && { [ -f "$TEA/teacher_manifest.parquet" ] || [ "$n" -ge "$THRESH" ]; }; then
    say "T1 done (images=$n, downloader gone)"; break
  fi
  say "waiting T1 (images=$n, downloader=$dl)"; sleep 300
done

# --- wait for GPU + historic-inference workflow to clear (2 consecutive checks) ---
cc=0
while true; do
  busy=0
  pgrep -af 'historic_inference/.venv' >/dev/null 2>&1 && busy=1
  gpu=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
        | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
  [ "${gpu:-0}" -gt 0 ] && busy=1
  if [ "$busy" -eq 0 ]; then cc=$((cc+1)); else cc=0; fi
  [ "$cc" -ge 2 ] && break
  say "waiting GPU/historic clear"; sleep 120
done
say "GPU clear — starting T2"
cd "$ROOT"

# --- T2: embed teacher images (GPU) ---
nice -n 10 $CONDA python bidirectional_model/texture_encoder.py embed >> "$LOG" 2>&1; rc=$?
say "T2 embed rc=$rc"
if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
  say "T2 interrupted (paused) — checkpoint saved; re-run this driver to resume"; exit "$rc"
fi
[ "$rc" -ne 0 ] && { say "T2 embed FAILED rc=$rc — stop"; exit "$rc"; }
$CONDA python -c "
import numpy as np, pandas as pd
E=np.load('$TEA/teacher_embeddings.npy'); L=pd.read_parquet('$TEA/teacher_labels.parquet')
assert E.shape[0]==len(L)>0 and E.shape[1]==4096, (E.shape,len(L))
assert np.isfinite(E.astype('float32')).all()
print('T2 health OK', E.shape)" >> "$LOG" 2>&1 || { say "T2 HEALTH FAIL — stop"; exit 1; }

# --- T3: build reference prototypes (CPU) ---
nice -n 10 $CONDA python bidirectional_model/texture_encoder.py prototypes >> "$LOG" 2>&1
say "T3 prototypes rc=$?"
$CONDA python -c "
import numpy as np, pandas as pd
P=np.load('$TEA/prototypes.npy'); I=pd.read_parquet('$TEA/prototypes_index.parquet')
assert P.shape[0]==len(I)>0 and P.shape[1]==4096
print('T3 health OK', P.shape)" >> "$LOG" 2>&1 || { say "T3 HEALTH FAIL — stop"; exit 1; }

say "=== TEACHER COMPLETE (T2+T3). NEXT: T4 texture channel + T5 heads+retrain (separate build). ==="
