#!/usr/bin/bash
# dino.txt bridge (rewritten 2026-09-02 after the audit): lint gate ->
# certify (photograph-content AUC gate, writes the marker on PASS) ->
# annotate (frame-level axis terms + patch-level term localization + the
# word->patch index; REFUSES without a valid marker). Stops at the first
# non-zero rc. GPU 1 (4090), dinotxt env (own conda env; never baukultur_vpr).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
L=$R/v2_data/logs/dinotxt_axes.log
say() { echo "[dinotxt-run $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
say "=== lint gate ==="
( cd "$GP" && "$PY" -m py_compile dinotxt_bridge.py && "$PY" -m pyflakes dinotxt_bridge.py ) >> "$L" 2>&1
rc=$?; say "lint rc=$rc"; [ $rc -ne 0 ] && { say "ABORT: lint failed"; exit 1; }
say "=== certify (n_per_class=240) ==="
( cd "$GP" && "$PY" dinotxt_bridge.py certify --n-per-class 240 >> "$L" 2>&1 )
rc=$?; say "certify rc=$rc"
[ $rc -ne 0 ] && { say "ABORT: certification did not pass — annotate not run"; exit 2; }
say "=== annotate (n_frames=500/pole, caption-frame pilot scope) ==="
( cd "$GP" && "$PY" dinotxt_bridge.py annotate --n-frames 500 >> "$L" 2>&1 )
rc=$?; say "annotate rc=$rc"
[ $rc -ne 0 ] && { say "annotate finished with rc=$rc (3 = some axis skipped; 2 = marker refused)"; exit $rc; }
say "=== ALL DONE ==="
