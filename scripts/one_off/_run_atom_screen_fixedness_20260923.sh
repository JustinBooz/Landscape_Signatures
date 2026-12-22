#!/usr/bin/env bash
# Atom screen-fixedness within actual capture sequences (v2/atom_screen_fixedness_prereg.md).
# battery -> prepare -> pass1 (4 workers) -> pass2 (4 workers) -> finalize, each admitted through the
# ONE memory-gated queue (12 G). Resumable: every stage skips work with a verified receipt.
# Launch (persistent): systemd-run --user -p ManagedOOMPreference=avoid --unit atom-screen-fixedness-20260923 \
#   bash /home/jubooz/landscape_signatures/scripts/one_off/_run_atom_screen_fixedness_20260923.sh
set -euo pipefail
cd /home/jubooz/landscape_signatures
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SETTLE_S=30
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
SCRIPT=scripts/one_off/atom_screen_fixedness.py
LOG=v2_data/logs/atom_screen_fixedness_20260923.log
mkdir -p v2_data/logs
echo "[driver $(date '+%m-%d %H:%M:%S')] start" >> "$LOG"
for stage in "battery" "prepare" "pass1 --workers 4" "pass2 --workers 4" "finalize"; do
  name="screen-fixedness-${stage%% *}"
  echo "[driver $(date '+%m-%d %H:%M:%S')] stage: $stage" >> "$LOG"
  # shellcheck disable=SC2086
  bash scripts/one_off/_gated_run.sh 12 "$name" nice -n 5 "$PY" "$SCRIPT" $stage >> "$LOG" 2>&1
  echo "[driver $(date '+%m-%d %H:%M:%S')] done: $stage" >> "$LOG"
done
echo "[driver $(date '+%m-%d %H:%M:%S')] complete" >> "$LOG"
