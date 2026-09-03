#!/bin/bash
# _run_patch_backfill.sh — backfill patch-token sidecars for the PRE-RESTART
# 7B shards (the ~112 shards extracted before PATCH_TOKENS went live).
#
# MECHANISM (the audited path from PATCH_TOKENS.md): a shard whose .pt exists
# but whose .patch16x256.pt sidecar is missing is a "hole". We quarantine the
# .pt (-> .pt.stale) so the extractor's normal resume re-extracts that tar —
# now WITH tokens. The re-extracted embeddings are the same CLS values
# (certified: plain-vs-forward_features cosine = 1.000000, _sanity_patch_cls
# 2026-07-17); the .rows.json fingerprint is rewritten (backfilled=True).
#
# WHEN TO RUN (operator: see v2/PATCH_TOKEN_HANDOFF.md):
#   ONLY when v2stream-7b is idle/finished for the affected tar families —
#   this script REFUSES to run while the stream unit is active (same GPU).
#   Backfill cost ~= re-extracting ~112 shards (~1.1M imgs) ~= 21 GPU-hours.
#   MUST complete before build_corrected_manifest runs (or re-run it after —
#   the manifest fingerprints .pt bytes).
#
# LAUNCH:
#   systemd-run --user --unit=patch-backfill -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_run_patch_backfill.sh
#
# FLAGS: --dry-run (list holes, quarantine nothing), --batch N (default 10:
#   quarantine N at a time so an interruption leaves at most N re-extractions
#   pending), --include-glob 'fov90__*' (restrict families).
set -euo pipefail
GREP=/usr/bin/grep
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
REPO=/home/jubooz/landscape_signatures
PT_DIR=$REPO/training_data_v2_7b
CROPS=$REPO/v2_data/corrected_crops
EXTRACT=$REPO/scripts/archive_ingestion/extract_7b_embeddings.py
LOG=$REPO/v2_data/logs/patch_backfill.log
DRY=0; BATCH=10; GLOB='*'
while [ $# -gt 0 ]; do case "$1" in
  --dry-run) DRY=1;; --batch) BATCH=$2; shift;; --include-glob) GLOB=$2; shift;;
  *) echo "unknown flag $1"; exit 1;; esac; shift; done

say(){ echo "[$(date +%F' '%T)] $*" | tee -a "$LOG"; }

# refuse while the stream (same GPU + same output dir) or v2part-aim (same 5090)
# is running — dry-run is read-only and allowed anytime.
for _u in v2stream-7b v2part-aim; do
  if [ "$DRY" != 1 ] && systemctl --user is-active --quiet "$_u" 2>/dev/null; then
    echo "FATAL: $_u is ACTIVE — backfill shares the GPU and/or the output dir. Wait for it."; exit 1
  fi
done

# enumerate holes: .pt without .patch16x256.pt (Layer-B .patchfull256.pt sidecars are
# NOT holes — treating them as such would quarantine+destroy them, 2026-07-31 review #6)
mapfile -t HOLES < <(cd "$PT_DIR" && for f in $GLOB.pt; do
  case "$f" in *.patch16x256.pt|*.patchfull256.pt|*.stale) continue;; esac
  [ -f "${f%.pt}.patch16x256.pt" ] || echo "$f"
done | sort)
say "holes: ${#HOLES[@]} shards without token sidecars (glob: $GLOB)"
[ "${#HOLES[@]}" -eq 0 ] && { say "nothing to backfill."; exit 0; }
if [ "$DRY" = 1 ]; then printf '%s\n' "${HOLES[@]}" | head -20; say "(dry-run; nothing quarantined)"; exit 0; fi

# batched quarantine -> re-extract loop (extractor resume picks up .stale-freed tars)
i=0
while [ $i -lt ${#HOLES[@]} ]; do
  batch=("${HOLES[@]:$i:$BATCH}")
  say "batch $((i/BATCH+1)): quarantining ${#batch[@]} shards"
  for f in "${batch[@]}"; do mv "$PT_DIR/$f" "$PT_DIR/$f.stale"; done
  # full CLI (2026-07-31 review #3: bare --v2 fails validate_cli AFTER quarantining a
  # batch — the extractor needs its shard-dir allow-list + output dir, same as the stream)
  PATCH_TOKENS=1 EXTRACT_NUM_WORKERS=4 "$PY" "$EXTRACT" --v2 \
    --shard-dir "$CROPS/google/fov90" --shard-dir "$CROPS/mapillary_pano/fov90" \
    --shard-dir "$CROPS/apple/fov_capped" --shard-dir "$CROPS/mapillary_sequence/native" \
    --shard-dir "$CROPS/mapillary_pano_ch/fov90" \
    --output-dir "$PT_DIR" --compile --batch-size 48 >> "$LOG" 2>&1 || {
    say "FATAL: extractor rc=$? mid-batch — quarantined .pt.stale files remain for forensics"; exit 1; }
  # verify: every quarantined shard now has BOTH a fresh .pt and a sidecar
  for f in "${batch[@]}"; do
    [ -s "$PT_DIR/$f" ] || { say "FATAL: $f not re-extracted"; exit 1; }
    [ -s "$PT_DIR/${f%.pt}.patch16x256.pt" ] || { say "FATAL: ${f%.pt} sidecar still missing"; exit 1; }
    rm -f "$PT_DIR/$f.stale"
  done
  say "batch OK (${#batch[@]} shards re-extracted with tokens; .stale cleaned)"
  i=$((i+BATCH))
done
say "backfill COMPLETE: all holes filled."
