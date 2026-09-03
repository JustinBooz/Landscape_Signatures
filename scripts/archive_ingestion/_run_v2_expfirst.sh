#!/bin/bash
# _run_v2_expfirst.sh — EXPANSION-FIRST disk-relief driver (2026-07-19, session-death takeover;
# hardened same day per the adversarial review — findings #1-#10 in v2/CAMPAIGN_STATUS.md).
#
# WHY: root would run dry before finalization. Remaining pre-finalize demand ≈ 7B pair-backlog
# sidecars (~100GB) + 7B expansion sidecars (~107GB) + AIM/V-JEPA2 expansion slices (~75GB) +
# pano_ch tail (~50GB) against ~250GB free; the 1006GB corrected-expansion tree is only deletable
# after all-3-backbone expansion extraction + reconcile (finalize 8a/8b, D14). So this driver runs
# finalize's 8a/8b EARLY: it owns the GPU (stream stopped), extracts the expansion slice on all
# three backbones, reconciles (+ writes EXPANSION_RECONCILED.marker so the full reconcile stays
# green after the D14 delete), deletes the 1006GB tree, heals the seq offload (NV -> root; NV is
# 100% full and killed the seq-USB undistort with ENOSPC), finishes the seq-USB undistort, then
# relaunches the stream + the paused pano_ch lane. Finalize later finds every one of these steps
# done and skips them (idempotent by design).
#
# RE-RUNNABLE FROM THE TOP after a kill at ANY point: each phase is gated on its own on-disk state
# (EXPDIR presence, EXPANSION_RECONCILED.marker, symlink-vs-dir, .local staging, SEQ_USB_DONE).
# NOTE: an external kill (diskguard ALARM, oomd, manual stop) leaves the campaign HALTED — the
# stream/pano_ch are only relaunched by this driver's own paths; re-systemd-run it to resume.
#
# Repo rules honored: ONE GPU job at a time; strict-sequential; artifact-gated; fail LOUD;
# absolute conda path; /usr/bin/grep; transient units re-systemd-run after any stop.
# Launch:
#   systemd-run --user --unit=v2-expfirst -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_run_v2_expfirst.sh
set -uo pipefail
GREP=/usr/bin/grep
REPO=/home/jubooz/landscape_signatures
AI=$REPO/scripts/archive_ingestion
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CROPS=$REPO/v2_data/corrected_crops
PT7=$REPO/training_data_v2_7b
EXPDIR=$REPO/v2_data/expansion_crops/mapillary_expansion/native_corrected
RECONCILED=$REPO/v2_data/expansion_crops/mapillary_expansion/EXPANSION_RECONCILED.marker
NVSEQ="/media/jubooz/DISK_1/landscape_signatures_v2_offload/corrected_crops/mapillary_sequence"
SEQL=$CROPS/mapillary_sequence
SEQDST=$CROPS/mapillary_sequence.local
STAGE_NATIVE=$REPO/v2_data/corrected_crops/_usb_stage/mapillary_sequence/native
LOG=$REPO/v2_data/logs/expfirst.log
say(){ echo "[$(date +%F' '%T)] [expfirst] $*" | tee -a "$LOG"; }
die(){ say "FATAL: $*"; relaunch_stream_lanes; exit 1; }
free_gb(){ df --output=avail -B1G / | tail -1 | tr -d ' '; }
need_gb(){ [ "$(free_gb)" -ge "$1" ] || die "free space $(free_gb)GB < required ${1}GB before: $2"; }
# shards of EXPDIR still lacking a .pt in $1 (resume-aware disk budgeting — the static gates
# double-counted work already on disk after the 2026-07-28 reboot-resume)
miss_shards(){ local out=$1 n=0 b
  for t in "$EXPDIR"/*.tar; do b=$(basename "$t" .tar)
    [ -s "$out/native_corrected__${b}.pt" ] || n=$((n+1)); done
  echo $n; }
file_bytes(){ find "$1" -type f -printf '%s\n' | awk '{s+=$1}END{print s+0}'; }

relaunch_stream_lanes(){
  # Always leave the 7B stream running, even on failure (it only resumes idempotent extraction).
  if ! systemctl --user is-active --quiet v2stream-7b; then
    systemctl --user reset-failed v2stream-7b 2>/dev/null || true
    systemd-run --user --unit=v2stream-7b -p ManagedOOMPreference=avoid /usr/bin/bash -c \
      "bash $AI/_run_v2_stream_extract.sh >> $REPO/v2_data/logs/stream_7b.log 2>&1" \
      && say "v2stream-7b relaunched" || say "ERROR: v2stream-7b relaunch failed — relaunch by hand"
  fi
  # pano_ch (a ~50GB DOWNLOAD) resumes ONLY once the 1006GB delete has landed (review #6): before
  # that, restarting it re-fills exactly the constrained window the pause protects.
  if [ ! -d "$EXPDIR" ] && ! systemctl --user is-active --quiet v2run-panoch; then
    systemctl --user reset-failed v2run-panoch 2>/dev/null || true
    systemd-run --user --unit=v2run-panoch -p ManagedOOMPreference=avoid /usr/bin/bash -c \
      "bash $AI/_run_v2_panoch.sh >> $REPO/v2_data/logs/run_panoch.log 2>&1" \
      && say "v2run-panoch relaunched" || say "ERROR: v2run-panoch relaunch failed — relaunch by hand"
  fi
}

expansion_delete(){
  # Only ever called with $RECONCILED present. Idempotent across partial rm -rf (review #7).
  KEEP=$REPO/v2_data/expansion_crops/qc_retained_sample
  mkdir -p "$KEEP"
  ls "$EXPDIR"/*.tar 2>/dev/null | head -3 | while read -r t; do cp -n "$t" "$KEEP/" || true; done
  rm -rf "$EXPDIR" || die "rm -rf of the expansion tree failed"
  say "corrected-expansion tree DELETED (~1006GB freed; QC sample: $KEEP; re-downloadable by pinned id list per D14). Free now: $(free_gb)GB."
}

say "=== expansion-first relief driver starting (free $(free_gb)GB) ==="

# ---- phase A: expansion extraction + reconcile + delete (finalize 8a/8b, front-run) ---------------
if [ -f "$RECONCILED" ] && [ -d "$EXPDIR" ]; then
  # a previous run attested the reconcile but was killed mid-delete — just finish the delete
  say "EXPANSION_RECONCILED.marker present with a (partial) tree still on disk — finishing the delete."
  expansion_delete
elif [ -d "$EXPDIR" ]; then
  # 0. take the GPU: stop the stream (kill-safe; extractor resumes by .pt-exists)
  if systemctl --user is-active --quiet v2stream-7b; then
    systemctl --user stop v2stream-7b
    say "v2stream-7b stopped (mid-pass kill is safe; it is relaunched at the end)."
  fi
  # 1. sanity: the expansion single-frame port must pass its test battery
  "$PY" "$AI/_test_expansion_mode.py" >> "$LOG" 2>&1 || die "_test_expansion_mode.py FAILED"
  say "expansion-mode test battery OK."
  # 2. 7B expansion extraction (~6.65M imgs ≈ 5.3 GPU-days; patch tokens ON by default)
  # dynamic gate: ~90MB/shard (41 CLS + 41 patch + slack) for shards NOT yet extracted
  M7=$(miss_shards "$PT7")
  need_gb $(( M7 * 9 / 100 + 15 )) "7B expansion extraction ($M7 shards remaining)"
  EXTRACT_NUM_WORKERS=4 "$PY" "$AI/extract_7b_embeddings.py" --v2 --expansion \
    --shard-dir "$EXPDIR" --output-dir "$PT7" --compile --batch-size 48 >> "$LOG" 2>&1 \
    || die "7B expansion extraction FAILED (see failed_shards.txt / .pt.partial)"
  say "7B expansion extraction OK."
  # 3. AIM + V-JEPA2 expansion slices (finalize 8a, verbatim invocations).
  # Per-partner dynamic gates (~82MB/shard AIM = 41 CLS + 41 patch; ~58MB/shard vjepa2 =
  # 17 CLS + 41 patch): the original static 90GB gate under-counted PATCH sidecars and
  # double-counted resumed work. A vjepa2 gate failure here is the intended clean pause
  # point while disk relief (the incoming 2TB drive) lands — die() relaunches the stream,
  # and a re-run resumes exactly here.
  MA=$(miss_shards "$REPO/training_data_v2_aim")
  need_gb $(( MA * 82 / 1000 + 15 )) "AIM expansion slice ($MA shards remaining)"
  env LANDSCAPE_VARIANT=aim_v2 REDUCTION_TAG=native4096 "$PY" "$AI/extract_aim_embeddings.py" \
    --v2 --expansion --shard-dir "$EXPDIR" --output-dir "$REPO/training_data_v2_aim" >> "$LOG" 2>&1 \
    || die "AIM expansion extraction FAILED"
  say "AIM expansion slice OK."
  MV=$(miss_shards "$REPO/training_data_v2_vjepa2")
  need_gb $(( MV * 58 / 1000 + 15 )) "vjepa2 expansion slice ($MV shards remaining)"
  env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 "$PY" "$AI/extract_vjepa2_embeddings.py" \
    --v2 --expansion --shard-dir "$EXPDIR" --output-dir "$REPO/training_data_v2_vjepa2" >> "$LOG" 2>&1 \
    || die "vjepa2 expansion extraction FAILED"
  say "vjepa2 expansion slice OK."
  # 4. reconcile + ATTEST (writes $RECONCILED), then delete the 1006GB tree (finalize 8b)
  "$PY" "$AI/v2_reconcile.py" --source mapillary_expansion --attest >> "$LOG" 2>&1 \
    || die "expansion-slice reconcile FAILED — expansion tars NOT deleted; fix + re-run this driver"
  [ -f "$RECONCILED" ] || die "reconcile exited 0 but EXPANSION_RECONCILED.marker missing — refusing to delete"
  say "expansion slice reconciled + attested across all three backbones."
  expansion_delete
else
  say "expansion tree already deleted (marker $([ -f "$RECONCILED" ] && echo present || echo MISSING)) — skipping to the seq heal."
  [ -f "$RECONCILED" ] || say "WARNING: EXPDIR gone WITHOUT the reconciled marker — verify how it was deleted before trusting the expansion slice."
fi

# ---- phase B: heal the seq offload — move the tree back NV -> root (ENOSPC root cause) ------------
# State machine (review #4/#5/#8): symlink present -> rsync+verify+swap; path absent + .local
# present -> finish the swap; real dir + NV copy still present -> finish the NV delete.
if [ -L "$SEQL" ]; then
  need_gb 260 "seq tree move-back (~194GB)"
  rsync -a --delete "$NVSEQ/" "$SEQDST/" >> "$LOG" 2>&1 || die "seq move-back rsync FAILED"
  n_src=$(find "$NVSEQ" -type f | wc -l); n_dst=$(find "$SEQDST" -type f | wc -l)
  b_src=$(file_bytes "$NVSEQ");           b_dst=$(file_bytes "$SEQDST")
  [ "$n_src" -gt 0 ] || die "seq move-back: source has 0 files (NV unmounted?) — symlink untouched"
  { [ "$n_src" -eq "$n_dst" ] && [ "$b_src" -eq "$b_dst" ]; } \
    || die "seq move-back verify FAILED (files $n_src vs $n_dst, file-bytes $b_src vs $b_dst) — symlink untouched"
  rm "$SEQL" && mv "$SEQDST" "$SEQL" || die "seq symlink swap FAILED mid-way — resolve by hand ($SEQL / $SEQDST)"
  say "seq tree moved back to root (verified: $n_dst files, $b_dst bytes)."
fi
if [ ! -e "$SEQL" ] && [ -d "$SEQDST" ]; then
  mv "$SEQDST" "$SEQL" || die "seq swap completion FAILED"
  say "seq swap completed from a prior interrupted run."
fi
[ -d "$SEQL/native" ] || die "$SEQL/native missing after the heal — refusing to continue"
if [ -d "$SEQL" ] && [ ! -L "$SEQL" ] && [ -d "$NVSEQ" ]; then
  rm -rf "$NVSEQ" || die "NV seq-copy delete failed"
  say "NV seq copy deleted (no stale duplicate; ~194GB freed on NV)."
fi

# ---- phase C: hand the GPU back (undistort below is CPU-only; its per-tar writes are atomic) ------
relaunch_stream_lanes

# ---- phase D: finish the seq-USB undistort (15 remaining tars; ledger skips the 40 done) ----------
if [ ! -f "$REPO/v2_data/SEQ_USB_DONE.marker" ]; then
  "$PY" "$AI/undistort_seq.py" --src-dir "$STAGE_NATIVE" >> "$REPO/v2_data/logs/seq_usb.log" 2>&1 \
    || die "undistort_seq (USB remainder) FAILED"
  rm -rf "$REPO/v2_data/corrected_crops/_usb_stage"
  touch "$REPO/v2_data/SEQ_USB_DONE.marker"
  echo "[seq-usb] DONE @ $(date -Is) — USB seq identities corrected + released to native/ (expfirst relief driver)." \
    | tee -a "$REPO/v2_data/logs/seq_usb.log"
  say "seq-USB undistort complete; staging deleted; SEQ_USB_DONE.marker written."
fi

say "=== RELIEF COMPLETE — free $(free_gb)GB. Stream is chewing the pair backlog; finalize fires via v2fin-waiter once pano_ch completes + stream drains. ==="
