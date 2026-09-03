#!/bin/bash
# _run_v2_finalize.sh — the v2 FINALIZATION driver (the ordered chain from
# v2/CAMPAIGN_STATUS.md §Finalization). Built 2026-07-17 on takeover: the chain
# was documented but had no standalone driver (it lived in the disconnected
# operator's session). Strictly sequential, artifact-gated, fail-loud, ONE GPU
# job at a time. Idempotent: re-run resumes at the first missing artifact.
#
# PRECONDITION (enforced): all four download lanes complete —
#   google + apple CAMPAIGN_COMPLETE, pano_ch CAMPAIGN_COMPLETE, exp-finish DONE.
# Launched by _v2_finalize_waiter.sh (or by hand):
#   systemd-run --user --unit=v2-finalize -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_run_v2_finalize.sh
set -euo pipefail
GREP=/usr/bin/grep
REPO=/home/jubooz/landscape_signatures
AI=$REPO/scripts/archive_ingestion
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CROPS=$REPO/v2_data/corrected_crops
PT7=$REPO/training_data_v2_7b
HUB=$REPO/graph_pipeline/outputs_v2_7b
LOG=$REPO/v2_data/logs/finalize.log
say(){ echo "[$(date +%F' '%T)] [finalize] $*" | tee -a "$LOG"; }
die(){ say "FATAL: $*"; exit 1; }
have(){ [ -s "$1" ]; }

# ---- GPU pinning + tar allow-list (2026-07-31 review #1/#4) ---------------------
# The 7B (~23 GB) does not fit the 4090 and CUDA device order is not boot-stable:
# resolve the 5090 once and EXPORT it so every 7B step (4 backfill, 6 pano_ch, 7 M3)
# is pinned; 8c's vjepa2 branch overrides per-branch with the 4090. On a single-GPU
# box both vars are empty and default visibility applies.
GPU_5090=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' '/5090/{print $1; exit}')
GPU_4090=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' '/4090/{print $1; exit}')
[ -n "$GPU_5090" ] && export CUDA_VISIBLE_DEVICES="$GPU_5090"
# build_corrected_manifest REQUIRES the repeatable --tar-dir allow-list (the tar
# meta.json identity payload). These are the five crop lanes; deleted-source rows
# (D14 expansion) are handled by the builder's attested path, not by tar dirs.
TAR_DIRS=(--tar-dir "$CROPS/google/fov90" --tar-dir "$CROPS/mapillary_pano/fov90"
          --tar-dir "$CROPS/apple/fov_capped" --tar-dir "$CROPS/mapillary_sequence/native"
          --tar-dir "$CROPS/mapillary_pano_ch/fov90")
# CORE SUBSET lanes (user 2026-08-01: the subsampled+gated flickr/commons selection IS part of
# the core corpus — it fills the geographic gaps road photography cannot reach). Added only when
# present so a pre-subset re-run still works.
for _d in "$CROPS/flickr_core/native" "$CROPS/commons_core/native"; do
  if [ -d "$_d" ] && [ -n "$(ls -A "$_d"/*.tar 2>/dev/null)" ]; then TAR_DIRS+=(--tar-dir "$_d"); fi
done
# D14 identity sidecar: the 1,331 expansion shards have no tars (deleted post-attest);
# their identity comes from the gated sidecar (build_expansion_identity_sidecar.py —
# refuses to exist unless QC-exact + totals-exact). Every manifest pass needs it.
EXP_IDENT=$REPO/v2_data/expansion_crops/mapillary_expansion/expansion_identity.parquet
IDENT_ARGS=(--deleted-source-identity "mapillary_expansion=$EXP_IDENT")
_wait_ident(){ while [ ! -s "${EXP_IDENT%.parquet}.GATES.json" ]; do
  say "waiting for the gated expansion identity sidecar ($EXP_IDENT)…"; sleep 600; done; }

# ---- 0. preconditions --------------------------------------------------------
for lane in "google:$REPO/v2_data/logs/run_google.log" "apple:$REPO/v2_data/logs/run_apple.log" \
            "pano_ch:$REPO/v2_data/logs/run_panoch.log"; do
  n=${lane%%:*}; f=${lane#*:}
  $GREP -q "CAMPAIGN_COMPLETE" "$f" 2>/dev/null || die "lane $n not complete ($f)"
done
$GREP -q "\[exp-finish\] DONE" "$REPO/v2_data/logs/exp_finish.log" 2>/dev/null \
  || die "expansion correction not complete (exp_finish.log)"
if ! $GREP -q "DONE\|COMPLETE" "$REPO/v2_data/logs/seq_usb.log" 2>/dev/null; then
  say "WARNING: seq USB slice (297,641 imgs, v2seq-waiter) not confirmed done — M1 will lack those" \
      "rows if it never fired. Proceeding per the four-lane gate; reconcile will count the gap."
fi
say "preconditions OK — all four lanes complete."

# ---- 1. signal drain + wait for the 7B stream --------------------------------
DRAIN=$REPO/v2_data/PHASE1_DONE.marker
[ -f "$DRAIN" ] || { echo "{\"written_by\":\"_run_v2_finalize.sh\",\"at\":\"$(date -Is)\"}" > "$DRAIN"; say "PHASE1_DONE.marker written"; }
say "waiting for v2stream-7b to drain (rc-gated inside the stream)…"
while systemctl --user is-active --quiet v2stream-7b 2>/dev/null; do sleep 60; done
$GREP -q "DRAINED" "$REPO/v2_data/logs/stream_7b.log" \
  || die "stream unit exited WITHOUT 'DRAINED' — check stream_7b.log + failed_shards.txt (drain was rc-refused?)"
say "7B stream DRAINED."

# ---- 2. manifest (first pass) -------------------------------------------------
if ! have "$HUB/V2_ALIGNMENT_ATTESTED.marker"; then
  _wait_ident
  env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY" "$AI/build_corrected_manifest.py" \
    --variant 7b_v2 --out-dir "$HUB" --write-marker "${TAR_DIRS[@]}" "${IDENT_ARGS[@]}" \
    >> "$LOG" 2>&1 || die "manifest pass 1 failed"
fi
have "$HUB/manifest.parquet" || die "manifest.parquet missing after pass 1"
say "manifest pass 1 OK."

# ---- 3. Layer-B sample list ----------------------------------------------------
SAMPLE=$PT7/patch_full_sample_uids.txt
if ! have "$SAMPLE"; then
  env LANDSCAPE_VARIANT=7b_v2 "$PY" "$AI/make_patch_sample_list.py" --variant 7b_v2 \
    --n 200000 --out "$SAMPLE" >> "$LOG" 2>&1 || die "Layer-B sample list failed"
fi
say "Layer-B list OK ($(wc -l < "$SAMPLE") uids)."

# ---- 4. patch-token backfill (~99 holes, ~21 GPU-h; Layer B rides along) -------
if [ "$(cd "$PT7" && for f in *.pt; do case "$f" in *.patch16x256.pt|*.patchfull256.pt) continue;; esac; \
      [ -f "${f%.pt}.patch16x256.pt" ] || echo x; done | wc -l)" -gt 0 ]; then
  PATCH_FULL_SAMPLE=$SAMPLE /usr/bin/bash "$AI/_run_patch_backfill.sh" >> "$LOG" 2>&1 \
    || die "patch backfill failed"
fi
say "patch backfill complete (no holes remain)."

# ---- 5. RE-RUN manifest (backfill rewrote .pt fingerprints) --------------------
env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY" "$AI/build_corrected_manifest.py" \
  --variant 7b_v2 --out-dir "$HUB" --write-marker "${TAR_DIRS[@]}" "${IDENT_ARGS[@]}" \
  >> "$LOG" 2>&1 || die "manifest pass 2 failed"
say "manifest pass 2 OK (post-backfill fingerprints)."

# ---- 6. pano_ch extraction ------------------------------------------------------
if [ -d "$CROPS/mapillary_pano_ch/fov90" ]; then
  EXTRACT_NUM_WORKERS=4 "$PY" "$AI/extract_7b_embeddings.py" --v2 \
    --shard-dir "$CROPS/mapillary_pano_ch/fov90" \
    --output-dir "$PT7" --compile --batch-size 48 >> "$LOG" 2>&1 || die "pano_ch 7B extraction failed"
  say "pano_ch 7B extraction OK."
fi

# ---- 7. M3 expansion extraction (GATED: 7B needs the expansion-mode port) -------
EXPDIR=$REPO/v2_data/expansion_crops/mapillary_expansion/native_corrected
if [ -d "$EXPDIR" ]; then
  if $GREP -q "not yet implemented" "$AI/extract_7b_embeddings.py" \
     || ! $GREP -q -- '"--expansion"' "$AI/extract_7b_embeddings.py"; then
    die "extract_7b_embeddings.py does NOT yet carry the expansion single-frame mode. Port it from \
extract_aim_embeddings.py (the 'owned, PATCHED' pattern), run _test_expansion_mode.py (must pass with \
7B patched), THEN re-run this driver — it resumes here. The stream is idle now, so the edit is safe \
(the deferred-port rule)."
  fi
  "$PY" "$AI/_test_expansion_mode.py" >> "$LOG" 2>&1 || die "_test_expansion_mode.py failed post-port"
  EXTRACT_NUM_WORKERS=4 "$PY" "$AI/extract_7b_embeddings.py" --v2 --expansion \
    --shard-dir "$EXPDIR" --output-dir "$PT7" --compile --batch-size 48 >> "$LOG" 2>&1 \
    || die "M3 expansion 7B extraction failed"
  say "M3 expansion 7B extraction OK."
fi

# ---- 8. AIM + V-JEPA2 extraction (one GPU job at a time) -------------------------
# DISK RESEQUENCING (2026-07-18): partners extract the EXPANSION FIRST, its slice is
# QC'd/reconciled, and the ~700 GB corrected-expansion tree is DELETED before the
# crop-dir passes — the tightest storage window of the campaign happens here, and
# D14 permits deletion "after all-3 extraction + QC" (Mapillary re-downloadable by
# pinned id list). Order per backbone: expansion pass -> crops pass.
_be_cfg(){ case $1 in
  aim)    X=$AI/extract_aim_embeddings.py;    OUT=$REPO/training_data_v2_aim;    V=aim_v2;    TAG=native4096 ;;
  vjepa2) X=$AI/extract_vjepa2_embeddings.py; OUT=$REPO/training_data_v2_vjepa2; V=vjepa2_v2; TAG=native1664 ;;
esac; }
# 8a. expansion slice on both partners first
for be in aim vjepa2; do
  _be_cfg $be
  if [ -d "$EXPDIR" ]; then
    env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$TAG "$PY" "$X" --v2 --expansion \
      --shard-dir "$EXPDIR" --output-dir "$OUT" >> "$LOG" 2>&1 || die "$be expansion extraction failed"
    say "$be expansion slice OK."
  fi
done
# 8b. QC + reconcile the expansion slice across all three backbones, then delete.
# --attest writes EXPANSION_RECONCILED.marker so the step-9 FULL reconcile stays green after the
# D14 deletion (it audits the marker's attested counts once the tars are gone). NOTE 2026-07-19:
# this whole block is normally front-run by _run_v2_expfirst.sh and skips here.
if [ -d "$EXPDIR" ]; then
  "$PY" "$AI/v2_reconcile.py" --source mapillary_expansion --attest >> "$LOG" 2>&1 \
    || die "expansion-slice reconcile FAILED — do NOT delete the expansion tars"
  say "expansion slice reconciled across backbones — deleting corrected-expansion tars (~700 GB; re-downloadable by pinned id list per D14)."
  KEEP=$REPO/v2_data/expansion_crops/qc_retained_sample
  mkdir -p "$KEEP"
  ls "$EXPDIR"/*.tar 2>/dev/null | head -3 | while read -r t; do cp -n "$t" "$KEEP/"; done   # D14 QC sample
  rm -rf "$EXPDIR"
  say "corrected-expansion tree deleted (QC sample retained: $KEEP)."
fi
# 8c. crop dirs on both partners.
# TWO-GPU SPLIT (2026-07-31, RTX 4090 installed): AIM on the 5090 and vjepa2 on the 4090
# run CONCURRENTLY — different physical devices, so the one-GPU-job rule (a per-DEVICE
# VRAM discipline, F9) is respected. Pinned by UUID via nvidia-smi (index order is not
# boot-stable). Separate logs avoid interleaving; a failure of either kills the unit
# cgroup (both jobs) and the idempotent resume re-runs only missing shards. Falls back
# to the original sequential loop when a second GPU is absent.
CROP_DIRS=()
for d in "$CROPS"/google/fov90 "$CROPS"/mapillary_pano/fov90 "$CROPS"/apple/fov_capped \
         "$CROPS"/mapillary_sequence/native "$CROPS"/mapillary_pano_ch/fov90; do
  if [ -d "$d" ]; then CROP_DIRS+=(--shard-dir "$d"); fi
done
# STANDALONE-PARTNER GUARDS (2026-07-31): v2part-aim / v2part-vjepa2 may be front-running these
# passes as standalone units (same output dirs, idempotent extractors). NEVER run a partner pass
# concurrently with ITS standalone — .pt.partial collision in the shared output dir. Each branch
# waits only for its OWN standalone (a blanket wait would idle the other GPU); afterwards the
# extractor no-ops on whatever the standalone finished and mops up any remainder.
_wait_unit(){ while systemctl --user is-active --quiet "$1"; do
                say "8c: waiting for standalone $1…"; sleep 300; done; }
# PER-DEVICE guard (2026-08-04): waiting on a named unit is NOT enough — 8c's vjepa2 branch was
# pinned to the 4090 while the AIM STANDALONE happened to be running there, and it OOM'd
# immediately (16.4 GB resident + a second model on a 24 GB card). The one-job rule is per
# PHYSICAL DEVICE, so poll the device itself: no compute process on that UUID = safe to start.
_wait_device_free(){
  local uuid="$1" who="${2:-job}" n
  while :; do
    n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null \
        | /usr/bin/grep -c "$uuid") || n=0
    [ "$n" -eq 0 ] && break
    say "8c: $who waiting — device ${uuid:0:12} busy ($n process(es))"; sleep 300
  done
}
# flock per OUTPUT DIR (review #5): the unit guards are TOCTOU-only; the lock makes a
# concurrent standalone/8c pair on the same output dir impossible. Standalone v2part-*
# launches MUST take the same lock (see the reboot checklist). GPU_5090/GPU_4090 are
# resolved+exported at the top of this script. Worker caps (review #9): both extractors
# default to 12 dataloader workers — 24 concurrent decode workers is the documented
# rc=139 BLAS/starvation class; cap at 8 each.
if [ -n "$GPU_5090" ] && [ -n "$GPU_4090" ]; then
  say "8c two-GPU split: aim->5090 + vjepa2->4090, concurrent (per-branch standalone guards)."
  ( _wait_unit v2part-aim; _wait_device_free "$GPU_5090" aim
    exec flock "$REPO/training_data_v2_aim/.extract.lock" \
      env CUDA_VISIBLE_DEVICES=$GPU_5090 LANDSCAPE_VARIANT=aim_v2 REDUCTION_TAG=native4096 \
      AIM_WORKERS=8 \
      "$PY" "$AI/extract_aim_embeddings.py" --v2 "${CROP_DIRS[@]}" --expect-dim 4096 \
      --output-dir "$REPO/training_data_v2_aim" ) >> "$LOG.8c_aim" 2>&1 & PID_A=$!
  ( _wait_unit v2part-vjepa2; _wait_device_free "$GPU_4090" vjepa2
    exec flock "$REPO/training_data_v2_vjepa2/.extract.lock" \
      env CUDA_VISIBLE_DEVICES=$GPU_4090 LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 \
      VJEPA_WORKERS=8 \
      "$PY" "$AI/extract_vjepa2_embeddings.py" --v2 "${CROP_DIRS[@]}" \
      --output-dir "$REPO/training_data_v2_vjepa2" ) >> "$LOG.8c_vjepa2" 2>&1 & PID_B=$!
  wait $PID_A || die "aim crop extraction failed (finalize.log.8c_aim)"
  wait $PID_B || die "vjepa2 crop extraction failed (finalize.log.8c_vjepa2)"
  say "8c both partner crop extractions OK (two-GPU)."
else
  say "8c sequential (second GPU not found)."
  _wait_unit v2part-aim; _wait_unit v2part-vjepa2
  for be in aim vjepa2; do
    _be_cfg $be
    flock "$OUT/.extract.lock" env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$TAG AIM_WORKERS=8 \
      VJEPA_WORKERS=8 "$PY" "$X" --v2 "${CROP_DIRS[@]}" \
      --output-dir "$OUT" >> "$LOG" 2>&1 || die "$be crop extraction failed"
    say "$be crop extraction OK."
  done
fi

# ---- 9. partner manifests + rowmap + reconcile ------------------------------------
for pair in "aim_v2:$REPO/graph_pipeline/outputs_v2_aim" "vjepa2_v2:$REPO/graph_pipeline/outputs_v2_vjepa2"; do
  V=${pair%%:*}; O=${pair#*:}
  T=native4096; [ "$V" = vjepa2_v2 ] && T=native1664
  env LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T "$PY" "$AI/build_corrected_manifest.py" \
    --variant "$V" --out-dir "$O" --write-marker "${TAR_DIRS[@]}" "${IDENT_ARGS[@]}" \
    >> "$LOG" 2>&1 || die "manifest ($V) failed"
done
env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY" \
  "$REPO/scripts/one_off/build_cross_variant_rowmap_v2.py" \
  --out "$HUB/cross_variant_alignment.parquet" >> "$LOG" 2>&1 || die "rowmap failed"
"$PY" "$AI/v2_reconcile.py" >> "$LOG" 2>&1 || die "v2_reconcile FAILED — ledger/crops/embeddings disagree"
say "FINALIZATION COMPLETE — reconcile clean. Next: the WS-F campaign (graph_pipeline/_run_wsf_v2.sh --dry-run first)."
