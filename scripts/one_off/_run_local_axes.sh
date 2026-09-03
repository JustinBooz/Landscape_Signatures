#!/usr/bin/bash
# Local-axis discovery lane (prereg v2/local_axis_discovery_prereg.md, s34).
# lint gate → battery (marker sha-pinned to the module; derive REFUSES without
# it) → derive over all zones × rungs A B C (checkpointed per zone×rung —
# re-runnable, finished cells are skipped). CPU-only; RAM ~16G peak (rung C
# views 20k × 4096 × 3 backbones + s32 whitening). Launched through the gated
# queue by _local_axes_waiter.sh at the end of the clustering/language sequence.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PYFLAKES=/home/jubooz/anaconda3/envs/dinotxt/bin/pyflakes
L=$R/v2_data/logs/local_axes.log
say() { echo "[local-axes $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "=== start: lint → battery → derive (rungs A B C, all zones) ==="
"$PYFLAKES" "$GP/s34_local_axes.py" >> "$L" 2>&1 && "$PY" -m py_compile "$GP/s34_local_axes.py" >> "$L" 2>&1
[ $? -ne 0 ] && { say "LINT FAILED"; exit 2; }
say "lint OK"
( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} \
    "$PY" s34_local_axes.py battery >> "$L" 2>&1 )
[ $? -ne 0 ] && { say "BATTERY FAILED — derive not run"; exit 3; }
say "battery PASS"
( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} \
    "$PY" s34_local_axes.py derive --rungs A B C --progress >> "$L" 2>&1 )
rc=$?
[ $rc -ne 0 ] && { say "DERIVE FAILED rc=$rc"; exit 4; }
say "LOCAL AXES DONE — $GP/outputs_v2_7b/local_axes/local_axes_report.md"
exit 0
