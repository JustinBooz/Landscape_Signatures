#!/bin/bash
# _v2_seq_usb_waiter.sh — REWRITTEN 2026-07-16 to correct barrel, not ship it raw.
#
# 297,641 mapillary_sequence identities exist ONLY on the rotational USB spindles; the 2026-07-15 SSD
# reshard skipped them. The ORIGINAL version of this script resharded them with `--drives all` STRAIGHT
# INTO native/ — which would have fed 297,641 barreled frames into M1 (the gate-scoring corpus) with a
# green reconcile (the integration audit's silent-corruption finding). This version stages them, fetches
# their OpenSfM lens params, undistorts, and only THEN releases to native/.
#
# It fires only after v2run-apple / v2run-google / v2run-mapillary_pano all drain — assert_io_safe()
# refuses `--drives all` while a v2run-* unit holds those spindles (the 29x seek-thrash). By then the
# expansion scrape is long done, so the lens backfill has the full Mapillary Graph budget.
#
# Pipeline (each stage crash-safe + resumable): reshard --drives all -> _hold_native_usb/  ->
# seq_lens_backfill (adds the USB ids to seq_lens_params.parquet) -> undistort_seq -> native/.
# Repo rules: absolute conda path, /usr/bin/grep, gate on artifacts, fail LOUD.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
SEQ=$REPO/v2_data/corrected_crops/mapillary_sequence
# ShardWriter writes to <out-root>/mapillary_sequence/native, so the staging OUT-ROOT is a sibling of
# corrected_crops's seq dir; the actual staged tars land in STAGE_NATIVE. shard-start 1000 keeps them
# clear of the held tars (000000-000036) once both are undistorted into the real native/.
STAGE_ROOT=$REPO/v2_data/corrected_crops/_usb_stage
STAGE_NATIVE=$STAGE_ROOT/mapillary_sequence/native
LOG=$REPO/v2_data/logs/seq_usb.log
cd "$REPO/scripts/archive_ingestion" || exit 1
mkdir -p "$STAGE_NATIVE"

echo "[seq-usb] armed @ $(date -Is) — waiting for v2run-apple/google/mapillary_pano to drain" | tee -a "$LOG"
waited=0
while :; do
  busy=""
  for u in v2run-apple v2run-google v2run-mapillary_pano; do
    systemctl --user is-active --quiet "$u.service" && busy="$busy $u"
  done
  [ -z "$busy" ] && break
  [ $((waited % 24)) -eq 0 ] && echo "[seq-usb] blocked by:$busy ($(date -Is))" | tee -a "$LOG"
  waited=$((waited + 1)); sleep 300
done
echo "[seq-usb] spindles free @ $(date -Is) — starting USB reshard" | tee -a "$LOG"

# ---- 1. reshard the USB-only identities into the STAGING out-root (NOT native/) ----
before=$(ls -1 "$STAGE_NATIVE"/*.tar 2>/dev/null | wc -l)
"$PY" reshard_sequence_v2.py --drives all --out-dir "$STAGE_ROOT" --shard-start 1000 >> "$LOG" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "[seq-usb] FAIL: reshard rc=$rc — USB identities NOT staged; M1 incomplete." >&2; exit "$rc"
fi
after=$(ls -1 "$STAGE_NATIVE"/*.tar 2>/dev/null | wc -l)
if [ "$after" -le "$before" ]; then
  echo "[seq-usb] FAIL: reshard rc=0 but staged tars did not grow ($before -> $after) — USB drives" >&2
  echo "  not mounted, or --drives all resolved to the SSD only. Refusing to call this done." >&2; exit 1
fi
echo "[seq-usb] reshard done: $before -> $after staged tars @ $(date -Is)" | tee -a "$LOG"

# ---- 2. backfill lens params for the newly-staged USB ids (concurrent; clean Graph budget) ----
# --dirs is the staging native; fetch resumes from the raw parquet (held ids), so resolve imputes
# over held+USB together (a sequence can span both).
"$PY" seq_lens_backfill.py --rps 20 --batch 300 --workers 12 --dirs "$STAGE_NATIVE" >> "$LOG" 2>&1
rc=$?
[ "$rc" -ne 0 ] && { echo "[seq-usb] FAIL: lens backfill rc=$rc" >&2; exit "$rc"; }
echo "[seq-usb] lens backfill done @ $(date -Is)" | tee -a "$LOG"

# ---- 3. undistort the staged USB tars -> native/ (crash-safe; shard indices 1000+ clear held) ----
"$PY" undistort_seq.py --src-dir "$STAGE_NATIVE" >> "$LOG" 2>&1
rc=$?
[ "$rc" -ne 0 ] && { echo "[seq-usb] FAIL: undistort rc=$rc" >&2; exit "$rc"; }

touch "$REPO/v2_data/SEQ_USB_DONE.marker"
echo "[seq-usb] DONE @ $(date -Is) — USB seq identities corrected + released to native/." | tee -a "$LOG"
