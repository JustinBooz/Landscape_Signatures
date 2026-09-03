#!/bin/bash
# _v2_exp_finish.sh — autonomous expansion lens-correction finisher (2026-07-16).
#
# Fires when the expansion SCRAPE drains (CAMPAIGN_COMPLETE), then: backfill camera_parameters for the
# ~2.4M frames scraped before the FIELDS patch -> undistort the WHOLE perspective pool into
# native_corrected/ (crop_version=3; identity for unestimated). Frames scraped after the patch already
# carry params (verified: the newest tar had 46/50). Crash-safe + resumable at every stage.
#
# NOTE the expansion EXTRACTION (7B --expansion single-frame mode) is the M3 GPU phase and is NOT wired
# here: it is days out, the v2/patches/extract_7b_expansion_mode.patch predates today's fingerprint
# changes and must be reconciled by hand before touching the LIVE extractor. This driver stops at
# corrected tars ready in native_corrected/; the reconciler will show expansion extraction as pending.
#
# Repo rules: absolute conda path, /usr/bin/grep, gate on artifacts, fail LOUD.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ELOG=$REPO/v2_data/logs/expansion_scrape.log
LOG=$REPO/v2_data/logs/exp_finish.log
cd "$REPO/scripts/archive_ingestion" || exit 1

echo "[exp-finish] armed @ $(date -Is) — waiting for the expansion scrape to drain"
waited=0
while ! /usr/bin/grep -q "CAMPAIGN_COMPLETE" "$ELOG" 2>/dev/null; do
  if /usr/bin/grep -q "CAMPAIGN_GAVE_UP" "$ELOG" 2>/dev/null; then
    echo "[exp-finish] FAIL: expansion scrape GAVE UP — do not correct an incomplete corpus." >&2; exit 1
  fi
  [ $((waited % 60)) -eq 0 ] && echo "[exp-finish] waiting ($(tail -n1 "$ELOG" | /usr/bin/grep -oE '[0-9,]+ ok' | head -1))"
  waited=$((waited + 1)); sleep 60
done
echo "[exp-finish] scrape complete @ $(date -Is)"

# ---- 1. backfill camera_parameters for the pre-patch frames (concurrent; scrape is done, so the
#         Graph budget is fully ours) ----
"$PY" exp_lens_backfill.py --rps 20 --batch 300 --workers 12
rc=$?
[ "$rc" -ne 0 ] && { echo "[exp-finish] FAIL: exp_lens_backfill rc=$rc" >&2; exit "$rc"; }
echo "[exp-finish] param backfill done @ $(date -Is)"

# ---- 2. undistort every expansion tar -> native_corrected/ ----
"$PY" undistort_expansion.py
rc=$?
[ "$rc" -ne 0 ] && { echo "[exp-finish] FAIL: undistort_expansion rc=$rc" >&2; exit "$rc"; }

touch "$REPO/v2_data/EXP_CORRECTION_DONE.marker"
echo "[exp-finish] DONE @ $(date -Is) — corrected expansion tars in native_corrected/." | tee -a "$LOG"
echo "  NEXT (manual, M3 GPU phase): reconcile extract_7b_expansion_mode.patch with the current"
echo "  extractor, then extract native_corrected/ in --expansion single-frame mode." | tee -a "$LOG"
