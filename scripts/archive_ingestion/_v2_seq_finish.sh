#!/bin/bash
# _v2_seq_finish.sh — autonomous seq-correction finisher (2026-07-16).
#
# Removes the two manual dependencies the interactive build left behind:
#   (1) the expansion scrape is PAUSED (stopped to free the Graph budget for the seq lens backfill) —
#       it must resume, or it sits idle for days.
#   (2) the seq undistort step must run once the backfill's params land.
#
# Order: wait for backfill -> RESUME EXPANSION first (kills the paused landmine asap; it now carries
# camera_parameters via the FIELDS patch) -> undistort the 37 held seq tars into native/ (crash-safe,
# resumable) -> the 7B stream driver already lists mapillary_sequence/native, so it auto-extracts the
# corrected tars. Fail-loud on any error (the monitor watches this unit's Result).
#
# Repo rules: absolute conda path, /usr/bin/grep (profile wraps grep with ugrep), gate on ARTIFACTS.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
BLOG=$REPO/v2_data/logs/seq_lens_backfill.log
PARAMS=$REPO/v2_data/corrected_crops/mapillary_sequence/seq_lens_params.parquet
cd "$REPO" || exit 1

echo "[seq-finish] armed @ $(date -Is)"

# ---- 1. wait for the lens backfill + resolve to finish (params parquet written) ----
waited=0
while ! /usr/bin/grep -q "wrote .*seq_lens_params.parquet" "$BLOG" 2>/dev/null; do
  if ! systemctl --user is-active --quiet seq-lens-backfill.service; then
    /usr/bin/grep -q "wrote .*seq_lens_params.parquet" "$BLOG" 2>/dev/null && break
    echo "[seq-finish] FAIL: seq-lens-backfill unit is not active and never wrote the params parquet." >&2
    echo "  Last log: $(tail -n 2 "$BLOG" 2>/dev/null | tr '\n' ' ')" >&2
    exit 1
  fi
  [ $((waited % 20)) -eq 0 ] && echo "[seq-finish] waiting for backfill ($(tail -n 1 "$BLOG" | cut -c1-70))"
  waited=$((waited + 1)); sleep 30
done
[ -f "$PARAMS" ] || { echo "[seq-finish] FAIL: backfill logged done but $PARAMS missing" >&2; exit 1; }
echo "[seq-finish] backfill complete @ $(date -Is)"

# ---- 2. RESUME EXPANSION (patched FIELDS now carries camera_parameters on every new frame) ----
if ! systemctl --user is-active --quiet v2exp-scrape.service; then
  systemctl --user reset-failed v2exp-scrape.service 2>/dev/null
  systemd-run --user --unit=v2exp-scrape -p ManagedOOMPreference=avoid -p MemoryMax=24G \
    -p MemoryAccounting=yes -p WorkingDirectory="$REPO" \
    bash -c "bash $REPO/scripts/archive_ingestion/_run_v2_expansion.sh >> $REPO/v2_data/logs/expansion_scrape.log 2>&1"
  echo "[seq-finish] expansion RESUMED @ $(date -Is)"
else
  echo "[seq-finish] expansion already active — not restarting"
fi

# ---- 3. undistort the 37 held seq tars -> native/ (crash-safe; resumes via done_tars_undistort) ----
"$PY" scripts/archive_ingestion/undistort_seq.py
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "[seq-finish] FAIL: undistort_seq.py rc=$rc — seq NOT corrected; M1 not complete." >&2
  exit "$rc"
fi
echo "[seq-finish] seq undistort complete @ $(date -Is)"

# ---- 4. done. the stream extractor (mapillary_sequence/native in its --shard-dir list) auto-picks up.
touch "$REPO/v2_data/SEQ_CORRECTION_DONE.marker"
echo "[seq-finish] DONE @ $(date -Is) — corrected seq tars in native/; 7B extractor will consume them."
echo "  QC montage of severe corrections: graph_pipeline/outputs/qc/v2_visual/seq_undistort_qc.jpg"
