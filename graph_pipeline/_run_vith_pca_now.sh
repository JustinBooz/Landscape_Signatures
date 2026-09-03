#!/bin/bash
# One-shot (user-directed 2026-06-08): run the vith pca1024 PCA compression NOW,
# out of parity's phase-B order, with ws12 FROZEN so the PCA gets full memory
# bandwidth — overlapping it with vjepa2's GPU Leiden takes it off parity phase
# B's critical path. parity then SKIPS the rebuild (mmap exists) and goes straight
# to its GPU s04/s05/s06 for pca1024. Thaws ws12 on ANY exit (trap) so it never
# strands frozen, removes a partial mmap on failure (so parity rebuilds cleanly),
# and re-arms the PCA-yield watcher at the end to guard the remaining vjepa2 s07l
# ceiling window.
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
WS12=ws12-tier1.service
MMAP=outputs_vith16plus/pca_1024.mmap
LOG=vith_pca_now.log
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
thaw(){ systemctl --user show "$WS12" -p FreezerState --value 2>/dev/null | grep -q frozen \
  && { systemctl --user thaw "$WS12" 2>/dev/null; mark "THAW ws12"; }; }
trap 'thaw' EXIT INT TERM

mark "=== vith pca1024 NOW (PID $$) ==="
systemctl --user freeze "$WS12" 2>/dev/null && mark "ws12 FROZEN" || mark "WARN freeze failed (continuing)"
post ":snowflake: ws12 frozen — running vith pca1024 PCA now at full memory bandwidth (overlaps vjepa2 GPU Leiden; takes it off parity phase-B critical path)."

export LANDSCAPE_VARIANT=vith16plus REDUCTION_TAG=native1280 PYTHONUNBUFFERED=1
mark "START s03c vith pca1024 (full priority)"
$CONDA run --no-capture-output -n baukultur_vpr python s03c_pca_extra.py --dims 1024 \
  > parity_vith_s03c.log 2>&1
rc=$?
mark "END s03c rc=$rc"
thaw  # explicit; trap also covers it

if [ $rc -eq 0 ] && [ -f "$MMAP" ]; then
  SZ=$(stat -c %s "$MMAP" 2>/dev/null)
  post ":white_check_mark: vith pca1024 PCA DONE (mmap ${SZ} B) + ws12 THAWED, full speed. parity phase B will SKIP the rebuild (straight to GPU s04/s05/s06). Re-arming PCA-yield watcher for the s07l window."
  mark "success (mmap ${SZ} B)"
else
  rm -f "$MMAP"   # drop any partial so parity rebuilds cleanly in phase B
  post ":x: vith pca1024 PCA FAILED (rc=$rc) — parity_vith_s03c.log. Removed partial mmap; ws12 thawed; parity will rebuild normally in phase B."
  mark "FAILED rc=$rc — removed partial mmap"
fi

# Re-arm the yield watcher (guards the remaining vjepa2 s07l ceiling).
systemctl --user reset-failed ws12-pca-yield.service 2>/dev/null
systemd-run --user --collect -p ManagedOOMPreference=avoid --unit=ws12-pca-yield \
  bash "$PIPE/_run_ws12_pca_yield.sh" >/dev/null 2>&1 \
  && mark "PCA-yield watcher re-armed" || mark "WARN could not re-arm yield watcher"
mark "=== vith pca1024 NOW complete ==="
