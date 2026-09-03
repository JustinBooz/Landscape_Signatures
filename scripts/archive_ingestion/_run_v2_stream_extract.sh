#!/bin/bash
# _run_v2_stream_extract.sh — keep the GPU fed DURING Phase 1 (the parallelization win).
#
# The GPU (~17-18 GPU-days) is the campaign's critical path; the re-crop (~2-3 days of network/CPU)
# is not. So extraction must NOT wait for Phase 1 to finish. reproject_fix finalizes a tar every
# 5000 panos, and the extractors resume by ".pt exists" — so re-invoking the extractor as new tars
# land is safe, cheap (it skips done tars) and needs no new machinery.
#
# Loops until DRAIN_MARKER exists AND no new tars appeared for two consecutive passes.
# ONE GPU job at a time (repo rule: sequential driver, never parallel GPU lanes).
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CROPS=$REPO/v2_data/corrected_crops
DRAIN=$REPO/v2_data/PHASE1_DONE.marker
cd "$REPO/scripts/archive_ingestion"
idle=0
rc=0            # last pass's exit code; 0 across a no-dirs pass (nothing ran, so nothing failed)
# 2026-07-17 (operator): the M3 expansion also streams now — the 7B extractor carries the
# single-frame --expansion mode (ported + 74/74 tests; pair path byte-identical). Different
# SCHEMA ⇒ a SEPARATE invocation per pass (mixed allow-lists hard-error by design). Tars land
# progressively from the v2exp-finish undistorter.
EXPDIR=$REPO/v2_data/expansion_crops/mapillary_expansion/native_corrected
while :; do
  before=$(( $(find "$CROPS" -name '*.tar' 2>/dev/null | wc -l) \
           + $(find "$EXPDIR" -name '*.tar' 2>/dev/null | wc -l) ))
  # M1 framing = fov90 for google/pano (STAGING); apple has its single capped variant.
  DIRS=(); NDIRS=0
  # M1 = google/pano @ fov90 + apple capped + mapillary_sequence native (D6 re-extracts all seq rows).
  # seq was MISSING here until 2026-07-16: 37 tars / 366,010 images sat resharded-but-unextracted, and
  # M1 cannot be gate-scored without them.
  # 2026-07-17 (operator): pano_ch added to the LIVE stream so its 885k panos extract as tars
  # land instead of queueing for finalization — closes a multi-day GPU-idle window between
  # "M1 extraction caught up" and "pano_ch download complete". The finalizer's pano_ch step
  # is idempotent (skips extracted shards), so nothing double-runs.
  for d in "$CROPS"/google/fov90 "$CROPS"/mapillary_pano/fov90 "$CROPS"/apple/fov_capped \
           "$CROPS"/mapillary_sequence/native "$CROPS"/mapillary_pano_ch/fov90; do
    [ -d "$d" ] && [ -n "$(ls -A "$d"/*.tar 2>/dev/null)" ] && {
      DIRS+=(--shard-dir "$d"); NDIRS=$((NDIRS+1)); }
  done
  if [ "$NDIRS" -gt 0 ]; then
    # NDIRS, not ${#DIRS[@]}: DIRS holds TWO entries per dir (the --shard-dir flag AND the path),
    # so the old ${#DIRS[@]} logged "6 dir(s)" for the 3 real dirs — a 2x-wrong operator-facing count.
    echo "=== [stream] 7B pass over $NDIRS dir(s) @ $(date -Is) ==="
    EXTRACT_NUM_WORKERS=4 "$PY" extract_7b_embeddings.py --v2 "${DIRS[@]}" \
        --output-dir "$REPO/training_data_v2_7b" --compile --batch-size 48
    rc=$?
    echo "[stream] 7B pass rc=$rc @ $(date -Is)"
  else
    echo "[stream] no finalized tars yet @ $(date -Is)"
  fi
  # expansion pass (single-frame schema — separate invocation by design)
  if [ -d "$EXPDIR" ] && [ -n "$(ls -A "$EXPDIR"/*.tar 2>/dev/null)" ]; then
    echo "=== [stream] 7B EXPANSION pass @ $(date -Is) ==="
    EXTRACT_NUM_WORKERS=4 "$PY" extract_7b_embeddings.py --v2 --expansion \
        --shard-dir "$EXPDIR" \
        --output-dir "$REPO/training_data_v2_7b" --compile --batch-size 48
    rc_exp=$?
    echo "[stream] expansion pass rc=$rc_exp @ $(date -Is)"
    [ "$rc_exp" -ne 0 ] && rc=$rc_exp      # drain stays rc-gated across BOTH schemas
  fi
  after=$(( $(find "$CROPS" -name '*.tar' 2>/dev/null | wc -l) \
          + $(find "$EXPDIR" -name '*.tar' 2>/dev/null | wc -l) ))
  # Drain is RC-GATED. The extractor returns 1 if ANY shard failed, and every pass retries the
  # failures (a shard with no .pt is `remaining` again next pass) — so rc!=0 on the pass we drain
  # on means those shards are PERMANENTLY unextractable. Exiting 0 there would print "DRAINED",
  # make systemd record success, and leave a lane that is missing shards looking complete: the
  # lying-marker failure this repo has been bitten by before.
  if [ -f "$DRAIN" ] && [ "$before" -eq "$after" ]; then
    idle=$((idle+1))
    if [ $idle -ge 2 ]; then
      if [ "$rc" -ne 0 ]; then
        echo "[stream] DRAIN REFUSED — phase1 done and no new tars, but the last pass exited" >&2
        echo "  rc=$rc: shards failed and stayed failed across retries. This lane is INCOMPLETE." >&2
        echo "  Read $REPO/training_data_v2_7b/failed_shards.txt before treating it as extracted" >&2
        echo "  (.pt.partial files mark row-count reconciliation misses)." >&2
        exit 1
      fi
      echo "[stream] DRAINED — phase1 done, no new tars, last pass rc=0"; exit 0
    fi
  else idle=0; fi
  sleep 600
done
