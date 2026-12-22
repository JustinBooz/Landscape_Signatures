#!/usr/bin/env bash
# Isolated-signal reconstruction (v2/isolated_signal_recomputation_prereg.md, registered 2026-09-24 03:53; battery 6/6 03:57):
# build the three arms' memmaps in one pass over the pooled parts → full-row identity attestation → per-source/STL summary. CPU only.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$REPO/v2_data/logs/isolated_signal_reconstruction_20260924.log
say(){ echo "[iso-build $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
say "=== [1] build (6 workers) ==="
nice -n 10 "$PY" scripts/one_off/isolated_signal_reconstruction.py build --workers 6 >>"$L" 2>&1; rc=$?; say "build rc=$rc"; [ $rc -ne 0 ] && exit 2
say "=== [2] attest ==="
nice -n 10 "$PY" scripts/one_off/isolated_signal_reconstruction.py attest >>"$L" 2>&1; rc=$?; say "attest rc=$rc"; [ $rc -ne 0 ] && exit 3
say "=== [3] summary ==="
nice -n 10 "$PY" scripts/one_off/isolated_signal_reconstruction.py summary >>"$L" 2>&1; say "summary rc=$?"
say "=== DONE ==="
